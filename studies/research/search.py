"""BM25 search over the closed corpus, as a LangChain tool."""

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from examples.appeal.search import BM25

CORPUS = Path(__file__).parent.parent / "corpus" / "pages.jsonl.gz"
_PASSAGE_CHARS = 1200
RESULTS = 4


def pages(path: Path = CORPUS) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def passages(page: dict[str, Any]) -> list[str]:
    """The page split into passages of whole paragraphs, up to about 1,200 characters each."""
    out: list[str] = []
    current = ""
    for paragraph in page["text"].split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if current and len(current) + len(paragraph) > _PASSAGE_CHARS:
            out.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        out.append(current)
    return out


@cache
def _index(path: Path = CORPUS) -> tuple[list[tuple[str, str]], BM25]:
    entries = [(page["title"], text) for page in pages(path) for text in passages(page)]
    return entries, BM25([f"{title}\n{text}" for title, text in entries])


@tool
def search_corpus(query: str) -> str:
    """Search the library of health and medicine articles. Returns the best passages."""
    entries, index = _index()
    hits = index.search(query, RESULTS)
    if not hits:
        return "No results."
    return "\n\n".join(f"[{entries[i][0]}]\n{entries[i][1]}" for i in hits)
