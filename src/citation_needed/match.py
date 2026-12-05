"""Decide whether one claim backs up another, and if not, whether it looks like a changed copy."""

from collections.abc import Sequence
from decimal import Decimal
from difflib import SequenceMatcher
from itertools import permutations

from citation_needed.claims import Claim, DateValue, Kind, is_measure

_NUMERIC = frozenset({Kind.MONEY, Kind.PERCENT, Kind.QUANTITY})
_QUOTE_SIMILARITY = 0.75
_NAME_SIMILARITY = 0.8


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
    if now.year is not None and was.year is not None and now.year != was.year:
        return "year changed", abs(now.year - was.year) == 1
    return "different date", False


def _number_change(source: Claim, claim: Claim) -> tuple[str, bool]:
    was = source.number if source.number is not None else source.value
    now = claim.number if claim.number is not None else claim.value
    assert isinstance(was, Decimal) and isinstance(now, Decimal)
    if (
        was == now
        and source.written_unit
        and claim.written_unit
        and source.written_unit != claim.written_unit
    ):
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
