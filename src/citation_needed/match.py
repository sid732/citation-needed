"""Decide whether one claim backs up another, and if not, whether it looks like a changed copy."""

import re
from collections.abc import Sequence
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import permutations

from citation_needed.claims import Claim, DateValue, Kind, is_measure
from citation_needed.text import STOPWORDS, bare, words

_NUMERIC = frozenset({Kind.MONEY, Kind.PERCENT, Kind.QUANTITY})
_QUOTE_SIMILARITY = 0.75
_NAME_SIMILARITY = 0.8
_NAME_GAP = 3
_QUOTE_GAP = re.compile(r"\s*(?:\[[^\]]*\]|\.\.\.|\u2026)\s*")


def anchors(source: Claim, claim: Claim) -> int:
    """How many words the two claims share around their values. A shared unit counts as one."""
    shared = len(source.context & claim.context)
    unit = claim.written_unit
    if unit and (unit == source.written_unit or unit in source.context):
        shared += 1
    return shared


def distinctive(claim: Claim) -> bool:
    """True for values rare enough that matching the value alone is enough."""
    if claim.kind in (Kind.CODE, Kind.QUOTE, Kind.NAME):
        return True
    if isinstance(claim.value, DateValue):
        return claim.value.as_date() is not None
    number = claim.number if claim.number is not None else claim.value
    return isinstance(number, Decimal) and len(_significant(number)) >= 3


def same_value(source: Claim, claim: Claim) -> bool:
    """True if source states the claim's value. Units and precision are taken into account."""
    a, b = source.value, claim.value
    if isinstance(a, DateValue) and isinstance(b, DateValue):
        return a.covers(b)
    if source.kind is not claim.kind:
        pair = {source.kind, claim.kind}
        unitless = source.unit if claim.kind is Kind.MONEY else claim.unit
        return pair == {Kind.MONEY, Kind.QUANTITY} and unitless is None and a == b
    if claim.kind is Kind.QUANTITY:
        if a == b and source.unit == claim.unit:
            return True
        if claim.number != source.number:
            return False
        if claim.unit is None or source.unit is None:
            return True
        return _same_thing(source, claim)
    if claim.kind is Kind.MONEY:
        return a == b and source.unit == claim.unit
    return a == b


def _same_thing(source: Claim, claim: Claim) -> bool:
    """For counts with different nouns after them ("1,200 hospital accounts" and "1,200
    accounts"), true when one noun shows up next to the other value. Two units of measure
    (weeks and months) never count as the same.
    """
    was, now = source.written_unit, claim.written_unit
    if not was or not now or (is_measure(was) and is_measure(now)):
        return False
    return now in source.context or was in claim.context


def supports(source: Claim, claim: Claim) -> bool:
    if not same_value(source, claim):
        return False
    return distinctive(claim) or anchors(source, claim) > 0


def change(source: Claim, claim: Claim) -> tuple[str, bool] | None:
    """If claim looks like source with its value changed, say how, and whether that's a known
    kind of slip (swapped digits, a scale error, a shifted date) rather than just a new value.
    """
    if same_value(source, claim) or not _comparable(source, claim):
        return None
    if claim.kind is Kind.CODE:
        return _code_change(str(source.value), str(claim.value))
    if claim.kind is Kind.NAME:
        ratio = similarity(str(source.value), str(claim.value))
        return ("spelled differently", True) if ratio >= _NAME_SIMILARITY else None
    if isinstance(source.value, DateValue) and isinstance(claim.value, DateValue):
        return _date_change(source.value, claim.value)
    return _number_change(source, claim)


def same_unit(source: Claim, claim: Claim) -> bool:
    """True if two numbers count or measure the same kind of thing."""
    if source.kind is not claim.kind:
        return False
    if claim.kind is Kind.PERCENT:
        return True
    return claim.unit is not None and claim.unit == source.unit


def quote_in(quote: str, text: str) -> bool:
    """True if text has the quote. An ellipsis or a bracketed edit ("expand[s]") in the quote
    stands for words left out or changed, so the pieces around it only have to appear in order.
    """
    if quote in text:
        return True
    pieces = [p for p in _QUOTE_GAP.split(quote) if p]
    if len(pieces) < 2:
        return False
    at = 0
    for piece in pieces:
        found = text.find(piece, at)
        if found < 0:
            return False
        at = found + len(piece)
    return True


class Tokens:
    """The words of a source, indexed for finding names in it."""

    def __init__(self, text: str) -> None:
        self.words = [bare(w).lower() for _, _, w in words(text)]
        self.where: dict[str, list[int]] = {}
        for i, w in enumerate(self.words):
            self.where.setdefault(w, []).append(i)
        kept = [i for i, w in enumerate(self.words) if w not in STOPWORDS]
        self.initials = "".join(self.words[i][0] for i in kept)
        self.initial_at = kept

    def spans(self, word: str) -> list[tuple[int, int]]:
        """Where a word of a name appears: as itself, as its plural or singular, or, for an
        acronym, as the words it stands for ("HHS" in "Health and Human Services").
        """
        low = bare(word).lower()
        forms = {low, low + "s"}
        if low.endswith("s") and len(low) > 3:
            forms.add(low[:-1])
        found = [(i, i + 1) for form in forms for i in self.where.get(form, [])]
        if word.isupper() and word.isalpha() and 2 <= len(word) <= 6:
            at = self.initials.find(low)
            while at >= 0:
                first, last = self.initial_at[at], self.initial_at[at + len(low) - 1]
                if last - first < 2 * len(low):
                    found.append((first, last + 1))
                at = self.initials.find(low, at + 1)
        return found

    def has_name(self, name: str) -> bool:
        """True if every word of the name appears, in order, with at most a few words between
        them: "President Reagan" in "President Ronald Reagan".
        """
        parts = name.split()
        ends = {end for _, end in self.spans(parts[0])}
        for part in parts[1:]:
            ends = {e for s, e in self.spans(part) if any(0 <= s - x <= _NAME_GAP for x in ends)}
            if not ends:
                return False
        return bool(ends)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def closest_wording(quote: str, text: str) -> tuple[float, str]:
    """The stretch of text that reads most like quote, and how close it is (0 to 1)."""
    target, words = quote.split(), text.split()
    if not words:
        return 0.0, ""
    n = len(target)
    matcher = SequenceMatcher(None, target, words, autojunk=False)
    blocks = sorted(matcher.get_matching_blocks()[:-1], key=lambda b: -b.size)[:10]
    best = (0.0, "")
    for block in blocks:
        first = max(0, block.b - block.a - 2)
        for start in range(first, min(len(words), first + 5)):
            window = words[start : start + n]
            score = SequenceMatcher(None, target, window, autojunk=False).ratio()
            if score > best[0]:
                best = (score, " ".join(window))
    return best


def quote_change(score: float) -> tuple[str, bool] | None:
    return ("worded differently", True) if score >= _QUOTE_SIMILARITY else None


def _comparable(source: Claim, claim: Claim) -> bool:
    if source.kind is claim.kind:
        return True
    return (
        source.kind in _NUMERIC
        and claim.kind in _NUMERIC
        and Kind.PERCENT
        not in (
            source.kind,
            claim.kind,
        )
    )


def _code_change(was: str, now: str) -> tuple[str, bool] | None:
    if len(now) < 3 or len(was) != len(now):
        return None
    diff = [i for i, (x, y) in enumerate(zip(was, now, strict=True)) if x != y]
    if len(diff) == 1:
        return "one character changed", True
    if len(diff) == 2 and diff[1] == diff[0] + 1 and was[diff[0]] == now[diff[1]]:
        return "characters swapped", True
    return None


def _date_change(was: DateValue, now: DateValue) -> tuple[str, bool]:
    if now.covers(was):
        return "more precise than the source", True
    then, when = was.as_date(), now.as_date()
    if then and when:
        if (now.month, now.day) == (was.day, was.month) and now.year == was.year:
            return "day and month swapped", True
        if (now.month, now.day) == (was.month, was.day):
            return "year changed", True
        days = (when - then).days
        direction = "later" if days > 0 else "earlier"
        plural = "" if abs(days) == 1 else "s"
        return f"{abs(days)} day{plural} {direction}", abs(days) <= 31
    same_month = now.month is None or was.month is None or now.month == was.month
    if now.year is not None and was.year is not None and now.year != was.year and same_month:
        return "year changed", abs(now.year - was.year) == 1
    return "different date", False


def _number_change(source: Claim, claim: Claim) -> tuple[str, bool] | None:
    was = source.number if source.number is not None else source.value
    now = claim.number if claim.number is not None else claim.value
    assert isinstance(was, Decimal) and isinstance(now, Decimal)
    if (
        was == now
        and source.written_unit
        and claim.written_unit
        and source.written_unit != claim.written_unit
    ):
        if not (is_measure(source.written_unit) and is_measure(claim.written_unit)):
            return None  # the same count of two different things is not a changed copy
        return f"unit changed from {source.written_unit} to {claim.written_unit}", True
    a, b = _significant(was), _significant(now)
    if a != b and sorted(a) == sorted(b):
        return "digits swapped", True
    if was and now and a == b:
        exponent = (now / was).normalize().as_tuple().exponent
        factor = 10 ** abs(int(exponent))
        bigger = "larger" if abs(now) > abs(was) else "smaller"
        return f"{factor:,} times {bigger}", True
    return "different value", False


def _significant(number: Decimal) -> str:
    digits = format(abs(number), "f").replace(".", "")
    return digits.strip("0") or "0"


def computation(claim: Claim, operands: Sequence[Claim]) -> tuple[str, Claim, Claim] | None:
    """Two values whose sum, difference, share or percent change gives the claim's value,
    to within the precision the claim is written at. Each value must share an anchor word
    with the claim, so unrelated numbers that happen to add up don't count.
    """
    target = claim.value
    if claim.kind not in _NUMERIC or not isinstance(target, Decimal) or not claim.step:
        return None
    if target == 0:
        return None
    tolerance = claim.step / 2
    if claim.kind is Kind.QUANTITY and claim.unit == "day":
        return _days_between(claim, target, tolerance, operands)
    usable = [
        op
        for op in operands
        if op.kind in (Kind.MONEY, Kind.QUANTITY)
        and isinstance(op.value, Decimal)
        and op.value != 0
        and anchors(op, claim) > 0
    ]
    best: tuple[int, str, Claim, Claim] | None = None
    for a, b in permutations(usable, 2):
        if a.kind is not b.kind or a.unit != b.unit or a.value == b.value:
            continue
        x, y = a.value, b.value
        assert isinstance(x, Decimal) and isinstance(y, Decimal)
        if claim.kind is Kind.PERCENT:
            options = [
                (x / y * 100, f"{a.text} / {b.text}"),
                ((x - y) / y * 100, f"({a.text} - {b.text}) / {b.text}"),
            ]
        elif a.kind is claim.kind and a.unit == claim.unit:
            options = [(x + y, f"{a.text} + {b.text}"), (x - y, f"{a.text} - {b.text}")]
        else:
            continue
        for value, formula in options:
            if abs(abs(value) - target) <= tolerance:
                score = anchors(a, claim) + anchors(b, claim)
                if best is None or score > best[0]:
                    best = (score, formula, a, b)
    return best[1:] if best else None


def _days_between(
    claim: Claim, target: Decimal, tolerance: Decimal, operands: Sequence[Claim]
) -> tuple[str, Claim, Claim] | None:
    """Two full dates the claim's number of days lies between ("14 days before the visit")."""
    dated = []
    for op in operands:
        if isinstance(op.value, DateValue) and anchors(op, claim) > 0:
            day = op.value.as_date()
            if day is not None:
                dated.append((day, op))
    best: tuple[int, str, Claim, Claim] | None = None
    for (d1, a), (d2, b) in permutations(dated, 2):
        if d1 >= d2 or abs(Decimal((d2 - d1).days) - target) > tolerance:
            continue
        score = anchors(a, claim) + anchors(b, claim)
        if best is None or score > best[0]:
            best = (score, f"{a.text} to {b.text}", a, b)
    return best[1:] if best else None
