"""Walk a trace in order and give every claim in every agent message a verdict."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from citation_needed.claims import Claim, DateValue, Kind, Vocabulary, extract_claims
from citation_needed.judge import Judge
from citation_needed.match import (
    Tokens,
    anchors,
    change,
    closest_wording,
    computation,
    quote_change,
    quote_in,
    same_unit,
    same_value,
    supports,
)
from citation_needed.text import (
    STOPWORDS,
    folded,
    readable,
    sentence_bounds,
    sentences,
    stem,
    word_line,
    words,
)
from citation_needed.trace import Event, Trace

_NUMERIC = frozenset({Kind.MONEY, Kind.PERCENT, Kind.QUANTITY})


class Verdict(StrEnum):
    GROUNDED = "grounded"
    RELAYED = "relayed"
    COMPUTED = "computed"
    LAUNDERED = "laundered"
    MUTATED = "mutated"
    FABRICATED = "fabricated"

    @property
    def ok(self) -> bool:
        """True for claims that trace to a source, directly or by arithmetic."""
        return self in (Verdict.GROUNDED, Verdict.RELAYED, Verdict.COMPUTED)

    @property
    def tone(self) -> str:
        """How reports color it: ok, calc (computed), warn (laundered) or bad."""
        if self is Verdict.COMPUTED:
            return "calc"
        if self is Verdict.LAUNDERED:
            return "warn"
        return "ok" if self.ok else "bad"


@dataclass(frozen=True, slots=True)
class Ref:
    """A place in the trace: the event, the text around the match, and the claim if there is one."""

    event: Event
    excerpt: str
    claim: Claim | None = None


@dataclass(frozen=True, slots=True)
class ClaimCheck:
    """The verdict on one claim in one agent message.

    source: the tool result or input the value traces to. For a mutated claim, the text it
        was changed from. For a laundered one, the hedged statement.
    via: the earlier agent message the claim was copied from, if it was copied.
    origin: for a bad claim copied from an earlier message, the message where it first appeared.
    inputs: for a computed claim, the values it was computed from.
    by_model: True if the model check found the source, not exact matching.
    """

    event: Event
    claim: Claim
    verdict: Verdict
    source: Ref | None = None
    via: Ref | None = None
    origin: Ref | None = None
    note: str = ""
    inputs: tuple[Ref, ...] = ()
    by_model: bool = False


@dataclass(frozen=True, slots=True)
class _Indexed:
    event: Event
    text: str
    claims: list[Claim]
    folded: str
    words: str
    tokens: Tokens


@dataclass(slots=True)
class _Fallback:
    judge: Judge | None
    calls_left: int
    passages: list[tuple[Event, str, frozenset[str]]] = field(default_factory=list)


def check_trace(
    trace: Trace, *, judge: Judge | None = None, max_model_calls: int = 20
) -> list[ClaimCheck]:
    """Give every claim in every agent message a verdict.

    With a judge, claims that would be fabricated get one more look: the judge sees the
    source sentences that share the most words with the claim and says whether any of them
    states it. At most max_model_calls claims go to the judge per trace.
    """
    texts = [readable(event.text) for event in trace]
    vocab = Vocabulary.build(texts)
    fallback = _Fallback(judge, max_model_calls)
    sources: list[_Indexed] = []
    messages: list[_Indexed] = []
    checks: list[ClaimCheck] = []
    for event, text in zip(trace, texts, strict=True):
        item = _Indexed(
            event, text, extract_claims(text, vocab), folded(text), word_line(text), Tokens(text)
        )
        if event.is_source:
            sources.append(item)
            if judge is not None:
                fallback.passages.extend(_passages(event, text))
            continue
        found = [_check(claim, item, sources, messages, checks, fallback) for claim in item.claims]
        checks.extend(found)
        messages.append(item)
    return checks


def summarize(checks: Iterable[ClaimCheck]) -> Counter[Verdict]:
    return Counter(check.verdict for check in checks)


def _check(
    claim: Claim,
    item: _Indexed,
    sources: list[_Indexed],
    messages: list[_Indexed],
    earlier: list[ClaimCheck],
    fallback: _Fallback,
) -> ClaimCheck:
    event = item.event
    if found := _support(claim, sources):
        hedge = found.claim.hedge if found.claim else None
        if hedge and not claim.hedge and not claim.attributed:
            return ClaimCheck(event, claim, Verdict.LAUNDERED, source=found, note=hedge)
        return ClaimCheck(event, claim, Verdict.GROUNDED, source=found)

    if previous := _relay(claim, earlier):
        via = Ref(previous.event, previous.claim.snippet, previous.claim)
        if previous.verdict.ok:
            hedge = previous.claim.hedge
            if hedge and not claim.hedge and not claim.attributed:
                return ClaimCheck(event, claim, Verdict.LAUNDERED, source=via, via=via, note=hedge)
            return ClaimCheck(
                event,
                claim,
                Verdict.RELAYED,
                source=previous.source,
                via=via,
                inputs=previous.inputs,
            )
        return ClaimCheck(
            event,
            claim,
            previous.verdict,
            source=previous.source,
            via=via,
            origin=previous.origin or via,
            note=previous.note,
        )

    if computed := _compute(claim, sources, earlier):
        formula, inputs = computed
        return ClaimCheck(event, claim, Verdict.COMPUTED, note=formula, inputs=inputs)

    if seen := _date_seen(claim, sources):
        return ClaimCheck(event, claim, Verdict.GROUNDED, source=seen)

    if changed := _change(claim, sources + messages):
        ref, note = changed
        return ClaimCheck(event, claim, Verdict.MUTATED, source=ref, note=note)

    if judged := _ask_model(claim, fallback):
        return ClaimCheck(event, claim, Verdict.GROUNDED, source=judged, by_model=True)
    return ClaimCheck(event, claim, Verdict.FABRICATED)


def _support(claim: Claim, sources: list[_Indexed]) -> Ref | None:
    if claim.kind is Kind.QUOTE:
        for item in reversed(sources):
            if quote_in(str(claim.value), item.folded):
                return Ref(item.event, str(claim.value))
        return None
    if claim.kind is Kind.NAME:
        for item in reversed(sources):
            if f" {claim.value} " in item.words:
                return Ref(item.event, _excerpt(item.text, str(claim.value)))
        for item in reversed(sources):
            if item.tokens.has_name(claim.text):
                return Ref(item.event, _excerpt(item.text, claim.text.split()[-1]))
        return None
    best: tuple[tuple[bool, int, int], Ref] | None = None
    for item in sources:
        for candidate in item.claims:
            if supports(candidate, claim):
                key = (not candidate.hedge, anchors(candidate, claim), item.event.seq)
                if best is None or key > best[0]:
                    best = (key, Ref(item.event, candidate.snippet, candidate))
    return best[1] if best else None


def _relay(claim: Claim, earlier: list[ClaimCheck]) -> ClaimCheck | None:
    for check in reversed(earlier):
        if supports(check.claim, claim):
            return check
    return None


def _compute(
    claim: Claim, sources: list[_Indexed], earlier: list[ClaimCheck]
) -> tuple[str, tuple[Ref, ...]] | None:
    where: dict[int, Event] = {}
    operands: list[Claim] = []
    for item in sources:
        for c in item.claims:
            where[id(c)] = item.event
            operands.append(c)
    for check in earlier:
        if check.verdict.ok:
            where[id(check.claim)] = check.event
            operands.append(check.claim)
    found = computation(claim, operands)
    if found is None:
        return None
    formula, a, b = found
    return formula, (Ref(where[id(a)], a.snippet, a), Ref(where[id(b)], b.snippet, b))


def _date_seen(claim: Claim, sources: list[_Indexed]) -> Ref | None:
    """A date that a source gives, even with no words in common around it. In a closed set of
    sources a date is specific enough on its own, and calling it unsourced would be wrong.
    """
    if not isinstance(claim.value, DateValue) or claim.value.year is None:
        return None
    for item in reversed(sources):
        for candidate in item.claims:
            if same_value(candidate, claim):
                return Ref(item.event, candidate.snippet, candidate)
    return None


def _change(claim: Claim, earlier: list[_Indexed]) -> tuple[Ref, str] | None:
    best: tuple[tuple[int, int, int], Ref, str] | None = None
    for item in earlier:
        if claim.kind is Kind.QUOTE:
            score, wording = closest_wording(str(claim.value), item.folded)
            found = quote_change(score)
            if found:
                key = (round(score * 100), 1, item.event.seq)
                if best is None or key > best[0]:
                    best = (key, Ref(item.event, wording), found[0])
            continue
        for candidate in item.claims:
            found = change(candidate, claim)
            if not found:
                continue
            note, shaped = found
            shared = anchors(candidate, claim)
            loose = claim.kind in (Kind.CODE, Kind.NAME)
            if not loose and shared < (1 if shaped else 2):
                continue
            partial = isinstance(claim.value, DateValue) and claim.value.as_date() is None
            if partial and shared < 2:
                continue  # one shared word is not enough to tie a bare year to another one
            if not shaped and claim.kind in _NUMERIC and not same_unit(candidate, claim):
                continue  # a different number of a different thing is a different fact
            key = (shared, int(shaped), item.event.seq)
            if best is None or key > best[0]:
                best = (key, Ref(item.event, candidate.snippet, candidate), note)
    return (best[1], best[2]) if best else None


def _passages(event: Event, text: str) -> list[tuple[Event, str, frozenset[str]]]:
    found = []
    for start, end in sentences(text):
        sentence = " ".join(text[start:end].split())
        if sentence:
            found.append((event, sentence, _stems(sentence)))
    return found


def _ask_model(claim: Claim, fallback: _Fallback) -> Ref | None:
    if fallback.judge is None or fallback.calls_left <= 0:
        return None
    wanted = _stems(claim.snippet)
    scored = [(len(wanted & p[2]), i, p) for i, p in enumerate(fallback.passages)]
    ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], -s[1]))[:5]
    if not ranked:
        return None
    fallback.calls_left -= 1
    picked = [p for _, _, p in ranked]
    index = fallback.judge(claim, [sentence for _, sentence, _ in picked])
    if index is None:
        return None
    event, sentence, _ = picked[index]
    return Ref(event, sentence)


def _stems(text: str) -> frozenset[str]:
    return frozenset(
        stem(w) for _, _, w in words(text) if w.lower() not in STOPWORDS and len(w) > 1
    )


def _excerpt(text: str, phrase: str) -> str:
    pattern = r"\b" + r"\W+".join(re.escape(w) for w in phrase.split()) + r"\b"
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return phrase
    lo, hi = sentence_bounds(text, m.start())
    return " ".join(text[lo:hi].split())[:160]
