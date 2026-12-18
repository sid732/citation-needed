"""Find the checkable claims in a piece of text.

A claim is a value that can be matched without a model: a number, an amount of money, a
percentage, a date, a code or identifier, a quoted string, or a proper name. Each claim
carries its normalized value and the words around it, which matching uses as anchors.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Self

from citation_needed.text import (
    STOPWORDS,
    at_sentence_start,
    bare,
    folded,
    sentence_bounds,
    stem,
    words,
)


class Kind(StrEnum):
    MONEY = "money"
    PERCENT = "percent"
    QUANTITY = "quantity"
    DATE = "date"
    CODE = "code"
    QUOTE = "quote"
    NAME = "name"


@dataclass(frozen=True, slots=True)
class DateValue:
    year: int | None
    month: int | None = None
    day: int | None = None

    def __str__(self) -> str:
        text = "----" if self.year is None else f"{self.year:04d}"
        if self.month is not None:
            text += f"-{self.month:02d}"
            if self.day is not None:
                text += f"-{self.day:02d}"
        return text

    @property
    def parts(self) -> tuple[int | None, int | None, int | None]:
        return (self.year, self.month, self.day)

    def covers(self, other: "DateValue") -> bool:
        """True if this date states everything other states, and agrees with it."""
        return all(b is None or a == b for a, b in zip(self.parts, other.parts, strict=True))

    def as_date(self) -> date | None:
        if self.year is None or self.month is None or self.day is None:
            return None
        return date(self.year, self.month, self.day)


Value = Decimal | DateValue | str


@dataclass(frozen=True, slots=True)
class Claim:
    kind: Kind
    value: Value
    text: str
    start: int
    end: int
    unit: str | None = None
    number: Decimal | None = None
    written_unit: str | None = None
    step: Decimal | None = field(default=None, compare=False)
    hedge: str | None = field(default=None, compare=False)
    attributed: bool = field(default=False, compare=False)
    context: frozenset[str] = field(default=frozenset(), compare=False)
    snippet: str = field(default="", compare=False)


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """Which words a corpus writes in lowercase, and which it capitalizes mid-sentence.

    A capitalized word that never shows up in lowercase is probably a name.
    """

    lower: frozenset[str] = frozenset()
    capitalized: frozenset[str] = frozenset()

    @classmethod
    def build(cls, texts: Iterable[str]) -> Self:
        lower: set[str] = set()
        capitalized: set[str] = set()
        for text in texts:
            for start, _, word in words(text):
                if word.islower():
                    lower.add(word)
                    lower.add(stem(word))
                elif word[0].isupper() and not at_sentence_start(text, start):
                    capitalized.add(bare(word).lower())
        return cls(frozenset(lower), frozenset(capitalized))


_MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for name in names
}
_MONTH = (
    r"(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DAY = r"(?P<d>\d{1,2})(?:st|nd|rd|th)?"
_DATE_PATTERNS = [
    re.compile(
        r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})"
        r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?(?![\w-])"
    ),
    re.compile(r"\b(?P<m>\d{1,2})/(?P<d>\d{1,2})/(?P<y>\d{4}|\d{2})\b"),
    re.compile(rf"\b{_MONTH}\s+{_DAY},?\s+(?P<y>\d{{4}})\b"),
    re.compile(rf"\b{_DAY}\s+{_MONTH},?\s+(?P<y>\d{{4}})\b"),
    re.compile(rf"\b{_MONTH},?\s+(?P<y>\d{{4}})\b"),
    re.compile(rf"\b{_MONTH}\s+{_DAY}\b(?!,?\s*\d)"),
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})\b(?!-)"),
]

_QUOTE = re.compile(r'"([^"\n]*)"|“([^”\n]*)”')
_KNOWN_TERMS = frozenset(
    {"ICD-9", "ICD-10", "ICD-10-CM", "ICD-10-PCS", "COVID-19", "SARS-COV-2", "UTF-8", "B2B"}
)
_LETTER_CODES = [
    re.compile(r"\b[A-TV-Z]\d[0-9AB]\.[0-9A-TV-Z]{1,4}\b"),
    re.compile(r"\b[A-Z0-9]+(?:-[A-Z0-9]+)+\b"),
    re.compile(r"\b[A-Z]{1,4}\d{5,}\b"),
    re.compile(r"\b[A-V]\d{4}\b"),
]
_CUE = re.compile(r"\b(?:ICD(?:-10(?:-CM)?)?|diagnos[ie]s|dx|CPT|HCPCS|LOINC|codes?)\b", re.I)
_CUED_CODES = [
    re.compile(r"\b[A-TV-Z]\d[0-9AB]\b"),
    re.compile(r"\b\d{4}[0-9FTU]\b"),
    re.compile(r"\b\d{1,5}-\d\b"),
]
_DIGIT_GROUPS = re.compile(r"\b\d{2,}(?:-\d{2,}){2,}\b")

_NUMBER = re.compile(r"(?<![\w.,/])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\.?\d|,\d{3}|/\d)")
_ONES = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen"]
_TEENS += ["sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_WORD_VALUES = {w: i for i, w in enumerate(_ONES, start=1)}
_WORD_VALUES.update({w: i for i, w in enumerate(_TEENS, start=10)})
_WORD_VALUES.update({w: i * 10 for i, w in enumerate(_TENS, start=2)})
_NUMBER_WORD = re.compile(
    rf"\b({'|'.join(_TENS + _TEENS + _ONES[1:])})(?:[- ]({'|'.join(_ONES)}))?\b", re.I
)

_PERCENT = re.compile(r"\s?(?:%|-?percent\b|per cent\b|pct\b)")
_SCALE = re.compile(
    r"(?:\s?(?P<word>hundred|thousand|million|billion|trillion)\b|(?P<abbr>k|K|M|MM|mn|bn|B)\b)"
)
_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "k": 1_000,
    "million": 1_000_000,
    "m": 1_000_000,
    "mm": 1_000_000,
    "mn": 1_000_000,
    "billion": 1_000_000_000,
    "b": 1_000_000_000,
    "bn": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_CURRENCY_AFTER = re.compile(r"\s?(?:dollars?|USD)\b")
_CURRENCY_BEFORE = re.compile(r"(?:US\$|\$|USD\s?|€|£)\s?$")
_CURRENCIES = {"$": "USD", "US$": "USD", "USD": "USD", "€": "EUR", "£": "GBP"}
_ATTACHED_UNIT = re.compile(r"-?([A-Za-zµμ]{1,8}(?:/[A-Za-z0-9.]*[A-Za-z0-9])?)\b")
_SPACED_UNIT = re.compile(r"[ -]([A-Za-zµμ]+(?:/[A-Za-z0-9.]*[A-Za-z0-9])?)(?:\s+([A-Za-z]+))?")
_LIST_MARKER = re.compile(r"[.)]\s")
# Numbers that name a part of a document ("criterion 4", "section 2.1", "4.A", "No. 3") are
# references, not facts, and are not checked. After a plural ("criteria 2 and 5") every
# number in the list is a label.
_LABEL_WORDS = (
    "criterion section step part item page chapter figure fig table line rule appendix "
    "exhibit paragraph question option article entry phase stage grade class type tier "
    "round wave version"
)
_LABEL_PLURALS = (
    "criteria sections steps parts items pages chapters figures tables lines rules "
    "appendices exhibits paragraphs questions options articles entries phases stages "
    "grades classes types tiers rounds waves versions"
)
_LABEL_NUMBER = r"\(?\d+(?:\.\d+)*(?:\.?[A-Za-z](?![A-Za-z])|\([a-z]\))?\)?"
_LABEL_RANGE = rf"\s*[-\u2013]\s*{_LABEL_NUMBER}"
_LABELED = re.compile(
    rf"(?:\b(?:{'|'.join(_LABEL_WORDS.split())})\.?\s*#?|\bno\.|#)\s*{_LABEL_NUMBER}"
    rf"(?:{_LABEL_RANGE}|\s*(?:,|and|or)\s*\(\d+\))*"
    rf"|\b(?:{'|'.join(_LABEL_PLURALS.split())})\s*#?\s*{_LABEL_NUMBER}"
    rf"(?:{_LABEL_RANGE}|\s*(?:,\s*(?:and|or|&)?|and|or|&)\s*{_LABEL_NUMBER})*"
    r"|\b\d+(?:\.\d+)*\.[A-Z](?![A-Za-z])",
    re.I,
)
# A number with one capital letter attached ("4A", "12B") labels a part of a document.
_LETTERED = re.compile(r"(?<![$€£\w.])\d{1,3}[A-H](?![A-Za-z0-9])")

_DURATIONS = {
    "second": ("second", 1),
    "sec": ("second", 1),
    "minute": ("minute", 1),
    "min": ("minute", 1),
    "hour": ("hour", 1),
    "hr": ("hour", 1),
    "day": ("day", 1),
    "week": ("day", 7),
    "wk": ("day", 7),
    "month": ("month", 1),
    "mo": ("month", 1),
    "year": ("month", 12),
    "yr": ("month", 12),
}
_UNIT_ABBREVIATIONS = frozenset(
    "mg mcg g kg lb ml l dl iu mmhg cm mm m km bpm hz kb mb gb tb ms mg/dl mg/kg kg/m2".split()
)
# Spelled-out units, mapped to the abbreviation so "9 pounds" and "9 lb" compare equal.
_UNIT_NAMES = {
    "pound": "lb",
    "lbs": "lb",
    "kilogram": "kg",
    "gram": "g",
    "milligram": "mg",
    "microgram": "mcg",
    "liter": "l",
    "litre": "l",
    "milliliter": "ml",
    "millilitre": "ml",
    "kilometer": "km",
    "kilometre": "km",
    "centimeter": "cm",
    "centimetre": "cm",
    "millimeter": "mm",
    "millimetre": "mm",
}
_ORDINALS = frozenset({"st", "nd", "rd", "th"})

_COMMON_CAPITALIZED = frozenset(
    """
    i dear sincerely regards re subject thank thanks please hello hi yes no ok note summary
    mr mrs ms dr prof st jr sr am pm q1 q2 q3 q4 monday tuesday wednesday thursday friday
    saturday sunday dob dos md rn np phd attn fyi asap
    """.split()
) | frozenset(_MONTHS)

_WINDOW = 8
_CONTRACTIONS = frozenset({"ve", "ll", "d", "m", "re", "t"})

_VALUE_HEDGES = [
    tuple(p.split())
    for p in [
        "about",
        "around",
        "approximately",
        "approx",
        "roughly",
        "nearly",
        "almost",
        "circa",
        "some",
        "up to",
        "as much as",
        "as many as",
        "as high as",
        "as low as",
        "near",
        "close to",
        "an estimated",
        "estimated",
    ]
]
_CLAIM_HEDGES = frozenset(
    """
    likely probably possibly perhaps maybe may might could reportedly apparently allegedly
    appears appear seems seem suggests suggest believed expected projected unconfirmed
    unverified estimated estimate potentially presumably possible thought
    """.split()
)
# Words that attribute a value to someone else. A claim that says where a figure comes from
# ("the article gives 107", "according to the CDC") keeps whatever doubt the source had.
_ATTRIBUTIONS = frozenset(
    """
    according says say said reports reported cites cited gives give puts put estimates
    """.split()
)


class _Scan:
    def __init__(self, text: str) -> None:
        self.text = text
        self.taken = bytearray(len(text))
        self.found: list[Claim] = []

    def free(self, start: int, end: int) -> bool:
        return not any(self.taken[start:end])

    def take(self, start: int, end: int) -> None:
        self.taken[start:end] = b"\x01" * (end - start)

    def add(self, kind: Kind, value: Value, start: int, end: int, **extra: object) -> None:
        self.take(start, end)
        self.found.append(
            Claim(
                kind=kind,
                value=value,
                text=self.text[start:end],
                start=start,
                end=end,
                hedge=_hedge(self.text, start, end),
                attributed=_attributed(self.text, start),
                context=_context(self.text, start, end),
                snippet=_snippet(self.text, start, end),
                **extra,  # type: ignore[arg-type]
            )
        )


def extract_claims(text: str, vocab: Vocabulary | None = None) -> list[Claim]:
    """Every claim in text, in order. Pass a vocabulary built from the whole run for names."""
    scan = _Scan(text)
    _quotes(scan)
    _dates(scan)
    _letter_codes(scan)
    _digit_codes(scan)
    _numbers(scan)
    _names(scan, vocab or Vocabulary.build([text]))
    return sorted(scan.found, key=lambda c: c.start)


def _quotes(scan: _Scan) -> None:
    for m in _QUOTE.finditer(scan.text):
        inner = m.group(1) or m.group(2) or ""
        if len(inner) > 400:
            continue
        value = folded(inner).strip(" .,;:")
        if len(value) >= 12 and len(value.split()) >= 3:
            scan.add(Kind.QUOTE, value, m.start(), m.end())


def _letter_codes(scan: _Scan) -> None:
    for pattern in _LETTER_CODES:
        for m in pattern.finditer(scan.text):
            code = m.group()
            if not scan.free(m.start(), m.end()):
                continue
            if code.upper() in _KNOWN_TERMS:
                scan.take(m.start(), m.end())
                continue
            if "-" in code and not (
                len(code) >= 5 and any(c.isdigit() for c in code) and any(c.isalpha() for c in code)
            ):
                continue
            scan.add(Kind.CODE, code.replace(".", "").upper(), m.start(), m.end())


def _dates(scan: _Scan) -> None:
    for pattern in _DATE_PATTERNS:
        for m in pattern.finditer(scan.text):
            if not scan.free(m.start(), m.end()):
                continue
            value = _date_value(m)
            if value is not None:
                scan.add(Kind.DATE, value, m.start(), m.end())


def _date_value(m: re.Match[str]) -> DateValue | None:
    groups = m.groupdict()
    year = int(groups["y"]) if groups.get("y") else None
    if year is not None and year < 100:
        year += 2000 if year < 70 else 1900
    if groups.get("mon"):
        month: int | None = _MONTHS[groups["mon"].lower().rstrip(".")]
    else:
        month = int(groups["m"]) if groups.get("m") else None
    day = int(groups["d"]) if groups.get("d") else None
    if year is not None and not 1800 <= year <= 2200:
        return None
    if month is not None and not 1 <= month <= 12:
        return None
    if day is not None:
        try:
            date(year or 2000, month or 1, day)
        except ValueError:
            return None
    return DateValue(year, month, day)


def _digit_codes(scan: _Scan) -> None:
    text = scan.text
    for m in _DIGIT_GROUPS.finditer(text):
        if scan.free(m.start(), m.end()):
            scan.add(Kind.CODE, m.group(), m.start(), m.end())
    for pattern in _CUED_CODES:
        for m in pattern.finditer(text):
            if scan.free(m.start(), m.end()) and _CUE.search(
                text[max(0, m.start() - 40) : m.start()]
            ):
                scan.add(Kind.CODE, m.group().upper(), m.start(), m.end())


def _numbers(scan: _Scan) -> None:
    text = scan.text
    labels = [m.span() for m in _LABELED.finditer(text)]
    labels += [m.span() for m in _LETTERED.finditer(text)]
    for m in _NUMBER.finditer(text):
        start, end = m.span()
        if not scan.free(start, end) or _is_list_marker(text, start, end):
            continue
        if len(m.group(1)) > 1 and m.group(1).startswith("0"):
            continue  # "07" in "07-13" is part of a date or an id, not an amount
        if re.fullmatch(r"0\d-", text[max(0, start - 3) : start]):
            continue  # and so is the "13"
        if any(a <= start < b for a, b in labels):
            continue
        number = Decimal(m.group(1).replace(",", "") + (m.group(2) or ""))
        plain_year = m.group(2) is None and "," not in m.group(1) and len(m.group(1)) == 4
        _number_claim(scan, number, start, end, plain_year and 1800 <= number <= 2200)
    for m in _NUMBER_WORD.finditer(text):
        start, end = m.span()
        if not scan.free(start, end):
            continue
        tens, ones = m.group(1).lower(), (m.group(2) or "").lower()
        if ones and tens not in _TENS:
            continue
        number = Decimal(_WORD_VALUES[tens] + _WORD_VALUES.get(ones, 0))
        _number_claim(scan, number, start, end, False, needs_unit=True)


def _is_list_marker(text: str, start: int, end: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    return not text[line_start:start].strip() and bool(_LIST_MARKER.match(text, end))


def _number_claim(
    scan: _Scan, number: Decimal, start: int, end: int, year: bool, needs_unit: bool = False
) -> None:
    text = scan.text
    before = _CURRENCY_BEFORE.search(text[max(0, start - 5) : start])
    currency = _CURRENCIES[before.group().strip()] if before else None
    if before:
        start -= len(before.group())

    step = Decimal(1).scaleb(min(0, _exponent(number)))
    if not currency and (pm := _PERCENT.match(text, end)):
        scan.add(Kind.PERCENT, number, start, pm.end(), number=number, step=step)
        return

    amount = number
    if sm := _SCALE.match(text, end):
        abbr = sm.group("abbr")
        if sm.group("word") or currency or abbr in ("M", "B", "bn", "mn", "MM"):
            scale = (sm.group("word") or abbr).lower()
            amount = number * _SCALES[scale]
            step *= _SCALES[scale]
            end = sm.end()

    if not currency and (cm := _CURRENCY_AFTER.match(text, end)):
        currency, end = "USD", cm.end()
    if currency:
        scan.add(Kind.MONEY, amount, start, end, unit=currency, number=amount, step=step)
        return

    number_end = end
    unit, end = _unit(text, end)
    if unit in _ORDINALS:
        return
    if year and amount == number and (unit is None or not is_measure(unit)):
        # "1938" in "the Act of 1938 followed" is a year, not a count of something.
        scan.add(Kind.DATE, DateValue(int(number)), start, number_end)
        return
    if needs_unit and unit is None:
        return
    if unit:
        unit = _UNIT_NAMES.get(unit, unit)
    canonical, factor = _DURATIONS.get(unit, (unit, 1)) if unit else (None, 1)
    scan.add(
        Kind.QUANTITY,
        amount * factor,
        start,
        end,
        unit=canonical,
        number=amount,
        written_unit=unit,
        step=step * factor,
    )


def _exponent(number: Decimal) -> int:
    exponent = number.as_tuple().exponent
    return exponent if isinstance(exponent, int) else 0


def _unit(text: str, end: int) -> tuple[str | None, int]:
    if m := _ATTACHED_UNIT.match(text, end):
        return stem(m.group(1)), m.end()
    m = _SPACED_UNIT.match(text, end)
    if not m:
        return None, end
    first, second = m.group(1), m.group(2)
    if is_measure(first):
        return stem(first), m.end(1)
    if second and is_measure(second) and first.islower() and first not in STOPWORDS:
        return stem(second), m.end(2)
    if first[0].islower() and first not in STOPWORDS:
        return stem(first), m.end(1)
    return None, end


def is_measure(word: str) -> bool:
    """True for units of measure (weeks, mg, kg/m2), as opposed to counted nouns (visits)."""
    low = word.lower()
    return low in _UNIT_ABBREVIATIONS or stem(low) in _DURATIONS or stem(low) in _UNIT_NAMES


def _names(scan: _Scan, vocab: Vocabulary) -> None:
    text = scan.text
    run: list[tuple[int, int, str]] = []
    for start, end, word in [*words(text), (len(text) + 1, len(text) + 1, "")]:
        is_name = bool(word) and scan.free(start, end) and _is_name_word(text, start, word, vocab)
        joined = bool(run) and text[run[-1][1] : start] == " "
        if is_name and (not run or joined):
            run.append((start, end, word))
            continue
        if run:
            first, last = run[0][0], run[-1][1]
            value = " ".join(bare(w).lower() for _, _, w in run)
            scan.add(Kind.NAME, value, first, last)
        run = [(start, end, word)] if is_name else []


def _is_name_word(text: str, start: int, word: str, vocab: Vocabulary) -> bool:
    w = bare(word)
    low = w.lower()
    if len(w) < 2 or not w[0].isupper() or low in _COMMON_CAPITALIZED or low in STOPWORDS:
        return False
    if "'" in w and w.split("'", 1)[1].lower() in _CONTRACTIONS:
        return False
    if any(c.isdigit() for c in w) or (w.isupper() and len(w) <= 4):
        return True
    if not w.isupper() and any(c.isupper() for c in w[1:]):
        return True
    if low in vocab.lower or stem(low) in vocab.lower:
        return False
    return not at_sentence_start(text, start) or low in vocab.capitalized


def _context(text: str, start: int, end: int) -> frozenset[str]:
    lo, hi = sentence_bounds(text, start)
    before: list[str] = []
    after: list[str] = []
    for s, e, word in words(text[lo:hi]):
        s, e = s + lo, e + lo
        low = word.lower()
        if low in STOPWORDS or len(low) < 2:
            continue
        if e <= start:
            before.append(stem(low))
        elif s >= end:
            after.append(stem(low))
    return frozenset(before[-_WINDOW:] + after[:_WINDOW])


def _hedge(text: str, start: int, end: int) -> str | None:
    """The hedge word that qualifies the claim, if any: "likely", "about", "estimated"."""
    lo, hi = sentence_bounds(text, start)
    before = [w for s, _, w in words(text[lo:start])]
    after = [w for s, _, w in words(text[end:hi])]
    if text[max(lo, start - 2) : start].strip() == "~":
        return "~"
    near = [w.lower() for w in before[-3:]]
    for phrase in _VALUE_HEDGES:
        # Only a hedge right before the value qualifies it: in "nearly two-thirds (64%)"
        # the "nearly" belongs to "two-thirds".
        if tuple(near[-len(phrase) :]) == phrase:
            return " ".join(phrase)
    for word in [*before[-8:], *after[:4]]:
        if word in _CLAIM_HEDGES:
            return word
    return None


def _attributed(text: str, start: int) -> bool:
    lo, _ = sentence_bounds(text, start)
    return any(w.lower() in _ATTRIBUTIONS for _, _, w in words(text[lo:start])[-8:])


def _snippet(text: str, start: int, end: int, width: int = 120) -> str:
    lo, hi = sentence_bounds(text, start)
    head = tail = ""
    if hi - lo > width:
        left = max(lo, start - (width - (end - start)) // 2)
        right = min(hi, left + width)
        if left > lo:
            space = text.find(" ", left, start)
            left = space + 1 if space >= 0 else left
            head = "..."
        if right < hi:
            space = text.rfind(" ", end, right)
            right = space if space >= 0 else right
            tail = "..."
        lo, hi = left, right
    return head + " ".join(text[lo:hi].split()) + tail
