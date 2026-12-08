from collections.abc import Iterator
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from citation_needed.capture import TraceRecorder
from citation_needed.gate import GATE_NAME, citation_gate

SOURCE = "Source: Acme revenue grew 13% in 2024."
BAD = "Acme revenue grew 13% in 2024. Acme holds 40% of the market."
GOOD = "Acme revenue grew 13% in 2024."


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    citation_retries: int


def build(replies: Iterator[str], checkpointer: Any = None, **gate_options: Any) -> Any:
    model = GenericFakeChatModel(messages=(AIMessage(r) for r in replies))

    def writer(state: State) -> dict[str, Any]:
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(State)
    graph.add_node("writer", writer)
    graph.add_node("gate", citation_gate("writer", next=END, **gate_options))
    graph.add_edge(START, "writer")
    graph.add_edge("writer", "gate")
    return graph.compile(checkpointer=checkpointer)


def last_text(state: dict[str, Any]) -> str:
    return str(state["messages"][-1].content)


def test_passes_sourced_answers_through() -> None:
    state = build(iter([GOOD])).invoke({"messages": [HumanMessage(SOURCE)]})
    assert last_text(state) == GOOD
    assert state["citation_retries"] == 0


def test_sends_the_agent_back_until_the_claims_check_out() -> None:
    state = build(iter([BAD, GOOD])).invoke({"messages": [HumanMessage(SOURCE)]})
    assert last_text(state) == GOOD
    feedback = [m for m in state["messages"] if m.name == GATE_NAME]
    assert len(feedback) == 1
    assert '"40%": fabricated, [citation needed]' in str(feedback[0].content)
    assert state["citation_retries"] == 0


def test_gives_up_after_max_retries_without_a_human() -> None:
    graph = build(iter([BAD] * 3), max_retries=2, ask_human=False)
    state = graph.invoke({"messages": [HumanMessage(SOURCE)]})
    assert len([m for m in state["messages"] if m.name == GATE_NAME]) == 2
    assert last_text(state) == BAD


@pytest.mark.parametrize(
    ("resume", "expected"),
    [
        ("approve", BAD),
        ("drop", GOOD),
        ({"edit": "Acme revenue grew 13% last year."}, "Acme revenue grew 13% last year."),
    ],
)
def test_asks_a_person_after_max_retries(resume: Any, expected: str) -> None:
    graph = build(iter([BAD] * 2), checkpointer=InMemorySaver(), max_retries=1)
    recorder = TraceRecorder()
    config: Any = {"configurable": {"thread_id": "1"}, "callbacks": [recorder]}

    paused = graph.invoke({"messages": [HumanMessage(SOURCE)]}, config)
    [pending] = paused["__interrupt__"]
    assert pending.value["agent"] == "writer"
    assert [c["claim"] for c in pending.value["claims"]] == ["40%"]

    state = graph.invoke(Command(resume=resume), config)
    assert last_text(state) == expected
    assert len([m for m in state["messages"] if isinstance(m, AIMessage)]) == 2


def test_bad_resume_value() -> None:
    graph = build(iter([BAD] * 2), checkpointer=InMemorySaver(), max_retries=1)
    config: Any = {"configurable": {"thread_id": "1"}}
    graph.invoke({"messages": [HumanMessage(SOURCE)]}, config)
    with pytest.raises(ValueError, match="resume with"):
        graph.invoke(Command(resume="maybe"), config)


def test_reads_the_recorder_when_there_is_one() -> None:
    recorder = TraceRecorder()
    graph = build(iter([BAD, GOOD]))
    state = graph.invoke({"messages": [HumanMessage(SOURCE)]}, {"callbacks": [recorder]})
    assert last_text(state) == GOOD
    assert [e.node for e in recorder.trace.messages] == ["writer", "writer"]


def test_needs_messages_or_a_recorder() -> None:
    class Plain(TypedDict):
        letter: str
        citation_retries: int

    graph = StateGraph(Plain)
    graph.add_node("gate", citation_gate("writer", next=END, output_key="letter"))
    graph.add_edge(START, "gate")
    with pytest.raises(ValueError, match="needs a TraceRecorder"):
        graph.compile().invoke({"letter": "Hello.", "citation_retries": 0})


def test_drop_keeps_paragraphs() -> None:
    letter = "Dear team,\n\nAcme revenue grew 13% in 2024. Acme holds 40% of the market.\n\nThanks."
    graph = build(iter([letter] * 2), checkpointer=InMemorySaver(), max_retries=1)
    config: Any = {"configurable": {"thread_id": "1"}}
    graph.invoke({"messages": [HumanMessage(SOURCE)]}, config)
    state = graph.invoke(Command(resume="drop"), config)
    assert last_text(state) == "Dear team,\n\nAcme revenue grew 13% in 2024.\n\nThanks."
