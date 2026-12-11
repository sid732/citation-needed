"""BM25 search over the demo's patient record and coverage policy, as LangChain tools."""

import json
import math
import re
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

DATA = Path(__file__).parent / "data"
_WORD = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.terms = [Counter(tokens(doc)) for doc in docs]
        self.lengths = [sum(terms.values()) for terms in self.terms]
        self.average = sum(self.lengths) / max(len(docs), 1)
        counts = Counter(word for terms in self.terms for word in terms)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in counts.items()}

    def search(self, query: str, k: int) -> list[int]:
        """Indexes of the k best documents, best first. Ones with no query word are left out."""
        words = set(tokens(query))
        scored: list[tuple[float, int]] = []
        for i, (terms, length) in enumerate(zip(self.terms, self.lengths, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * length / self.average)
            score = sum(
                self.idf[w] * terms[w] * (self.k1 + 1) / (terms[w] + norm)
                for w in words
                if terms[w]
            )
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [i for _, i in scored[:k]]


@cache
def _chart() -> tuple[list[dict[str, Any]], BM25]:
    bundle = json.loads((DATA / "patient.json").read_text())
    resources = [entry["resource"] for entry in bundle["entry"]]
    return resources, BM25([json.dumps(r) for r in resources])


@cache
def _policy() -> tuple[list[str], BM25]:
    text = (DATA / "policy.md").read_text()
    title = text.splitlines()[0].removeprefix("# ")
    sections = [f"{title}, {part.strip()}" for part in text.split("\n## ")[1:]]
    return sections, BM25(sections)


@tool
def search_chart(query: str) -> str:
    """Search the patient's medical record. Returns up to 6 matching FHIR resources as JSON."""
    resources, index = _chart()
    hits = sorted(index.search(query, 6))
    return json.dumps([resources[i] for i in hits], indent=1)


@tool
def search_policy(query: str) -> str:
    """Search the coverage policy. Returns up to 2 matching sections."""
    sections, index = _policy()
    hits = index.search(query, 2)
    return "\n\n".join(sections[i] for i in hits) or "No matching section."


def denial_notice() -> str:
    return (DATA / "denial.txt").read_text()
