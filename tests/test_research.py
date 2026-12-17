import gzip
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from citation_needed import TraceRecorder, check_trace
from studies.research import graph as research
from studies.research.search import passages, search_corpus

SOURCE = "[Insulin]\nInsulin was first given to a patient, Leonard Thompson, in January 1922."


@tool
def fake_search(query: str) -> str:
    """Search."""
    return SOURCE


def replies(*notes: str, final: str) -> Iterator[AIMessage]:
    plan = json.dumps({"subquestions": [f"Sub-question {i}" for i in range(len(notes))]})
    out = [plan]
    for text in notes:
        out += [json.dumps({"queries": ["insulin first patient"]}), text]
    out.append(final)
    return (AIMessage(r) for r in out)


def test_research_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(research, "search_corpus", fake_search)
    note = "Leonard Thompson got insulin in January 1922 (Insulin)."
    model = GenericFakeChatModel(
        messages=replies(note, note, final="Insulin was first given in January 1922.")
    )
    recorder = TraceRecorder()
    state = research.build_graph(model).invoke(
        {"question": "When was insulin first used?"}, {"callbacks": [recorder]}
    )
    assert research.answer(state) == "Insulin was first given in January 1922."
    nodes = [e.node for e in recorder.trace.messages]
    assert nodes == ["researcher", "researcher", "writer"]
    assert all(c.verdict.ok for c in check_trace(recorder.trace))


def test_research_gate_sends_the_writer_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(research, "search_corpus", fake_search)
    note = "Leonard Thompson got insulin in January 1922 (Insulin)."
    messages = list(replies(note, final="Insulin was first given in March 1923."))
    messages.append(AIMessage("Insulin was first given in January 1922."))
    model = GenericFakeChatModel(messages=iter(messages))
    graph = research.build_graph(model, gate=True, ask_human=False)
    config: Any = {"callbacks": [TraceRecorder()]}
    state = graph.invoke({"question": "When was insulin first used?"}, config)
    drafts = [m.text for m in state["messages"] if m.name == "writer"]
    assert drafts[-1] == "Insulin was first given in January 1922."
    assert len(drafts) == 2


def test_passages_keep_paragraphs_together() -> None:
    page = {"title": "T", "text": "\n\n".join(["a" * 700, "b" * 700, "c" * 100])}
    assert [len(p) for p in passages(page)] == [700, 802]


def test_search_corpus_uses_the_checked_in_corpus() -> None:
    path = Path(__file__).parent.parent / "studies" / "corpus" / "pages.jsonl.gz"
    with gzip.open(path, "rt") as f:
        assert sum(1 for _ in f) >= 250
    found = search_corpus.invoke({"query": "metformin lactic acidosis boxed warning"})
    assert "[Metformin Hydrochloride (metformin) drug label]" in found
