"""Text helpers shared by claim extraction and matching."""

import json
import re
from functools import lru_cache
from typing import Any

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me
    more most my no nor not now of off on once only or other our ours out over own per same she
    should so some such than that the their theirs them then there these they this those through
    to too under until up upon very via was we were what when where which while who whom why
    will with within without would you your yours may might must shall
    """.split()
)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:'[A-Za-z]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_ABBREVIATIONS = frozenset(
    "dr mr mrs ms prof st jr sr vs etc inc ltd co no fig approx e.g i.e p.o u.s".split()
)
_OPENERS = " \t*_#>`\"'\u201c\u2018([-\u2022"
_LIST_ITEM = re.compile(r"\s*(?:\d{1,3}|[A-Za-z])")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def stem(word: str) -> str:
    """Crude suffix stripping, good enough to make 'weeks' and 'week' compare equal."""
    w = word.lower()
    if w.endswith("'s"):
        w = w[:-2]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def bare(word: str) -> str:
    """The word without a trailing possessive."""
    return word[:-2] if word.endswith(("'s", "\u2019s")) else word


def word_line(text: str) -> str:
    """Lowercase words joined by single spaces, padded so ' jane doe ' finds whole words."""
    return " " + " ".join(bare(w).lower() for _, _, w in words(text)) + " "


def words(text: str) -> list[tuple[int, int, str]]:
    """Every word in text as (start, end, word)."""
    return [(m.start(), m.end(), m.group()) for m in _WORD.finditer(text)]


def _abbreviation_before(text: str, dot: int) -> bool:
    """True if the period at index dot closes an abbreviation like 'Dr.' rather than a sentence."""
    start = dot
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:dot].lower().strip("(\"'") in _ABBREVIATIONS


@lru_cache(maxsize=256)
def sentences(text: str) -> tuple[tuple[int, int], ...]:
    """(start, end) of every sentence in text. Line breaks also end a sentence."""
    spans = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        dot = m.start() - 1
        if "\n" not in m.group() and text[dot] == "." and _abbreviation_before(text, dot):
            continue
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return tuple((s, e) for s, e in spans if e > s)


def sentence_bounds(text: str, pos: int) -> tuple[int, int]:
    for start, end in sentences(text):
        if start <= pos < end:
            return start, end
    return pos, pos


def at_sentence_start(text: str, pos: int) -> bool:
    i = pos - 1
    while i >= 0 and text[i] in _OPENERS:
        i -= 1
    if i < 0 or text[i] in "\n!?:":
        return True
    if text[i] == ")":
        line = text[text.rfind("\n", 0, i) + 1 : i]
        return bool(_LIST_ITEM.fullmatch(line))
    return text[i] == "." and not _abbreviation_before(text, i)


def folded(text: str) -> str:
    """Lowercase, straight quotes and single spaces, for comparing wording."""
    text = text.translate(_FOLD).lower()
    return " ".join(text.split())


_FOLD = str.maketrans(
    {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-"}
)


def readable(text: str) -> str:
    """Render JSON as plain lines so the extractor sees keys next to their values."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return text
    try:
        data = json.loads(stripped)
    except ValueError:
        return text
    return _render(data)


def _key_words(key: str) -> str:
    return _CAMEL.sub(" ", key).replace("_", " ").lower()


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _render(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(_render(item) for item in value if item is not None)
    if not isinstance(value, dict):
        return _scalar(value)
    number = value.get("value")
    unit = value.get("unit")
    if isinstance(number, int | float) and isinstance(unit, str) and len(value) <= 4:
        return f"{_scalar(number)} {unit}"
    parts = []
    for key, item in value.items():
        if item is None or item in ("", [], {}):
            continue
        if isinstance(item, dict | list):
            inner = _render(item).replace("\n", "; ")
            parts.append(f"{_key_words(key)}: ({inner})")
        else:
            parts.append(f"{_key_words(key)}: {_scalar(item)}")
    return "; ".join(parts)
