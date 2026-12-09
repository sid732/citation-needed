from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from citation_needed.capture import TraceRecorder, node_path, to_text
from citation_needed.trace import EventKind
from citation_needed.verdicts import Verdict, check_trace


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


@tool
def search(query: str) -> str:
    """Search the filings."""
    return "Acme revenue grew 13% in 2024."


class Policies(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        return [Document("Imaging needs six weeks of therapy first.")]


def build(model: GenericFakeChatModel) -> Any:
    def researcher(state: State) -> dict[str, Any]:
        search.invoke({"query": "acme"})
        Policies().invoke("imaging")
        return {"messages": [model.invoke(state["messages"])]}

    def draft(state: State) -> dict[str, Any]:
        return {"messages": [model.invoke(state["messages"])]}

    writer = StateGraph(State)
    writer.add_node("draft", draft)
    writer.add_edge(START, "draft")
    writer.add_edge("draft", END)

    graph = StateGraph(State)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer.compile())
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", END)
    return graph.compile()


def test_records_a_graph_run() -> None:
    model = GenericFakeChatModel(
        messages=iter([AIMessage("Acme revenue grew 31%."), AIMessage("Final: Acme grew 31%.")])
    )
    recorder = TraceRecorder()
    build(model).invoke(
        {"messages": [HumanMessage("Brief me on Acme.")]}, {"callbacks": [recorder]}
    )

    trace = recorder.trace
    assert [(e.kind, e.node, e.name) for e in trace] == [
        (EventKind.INPUT, None, None),
        (EventKind.TOOL, "researcher", "search"),
        (EventKind.RETRIEVER, "researcher", "Policies"),
        (EventKind.MESSAGE, "researcher", None),
        (EventKind.MESSAGE, "writer/draft", None),
    ]
    assert trace.events[0].text == '{"messages": "Brief me on Acme."}'
    assert trace.events[1].step == 1
    assert [e.seq for e in trace] == list(range(5))

    growth = [c for c in check_trace(trace) if c.claim.text == "31%"]
    assert [(c.verdict, c.note) for c in growth] == [(Verdict.MUTATED, "digits swapped")] * 2
    assert growth[1].origin is not None and growth[1].origin.event.node == "researcher"


def test_tool_call_arguments_are_opt_in() -> None:
    call = AIMessage(
        "", tool_calls=[{"name": "answer", "args": {"total": "$4.2 million"}, "id": "1"}]
    )
    for flag, expected in ((False, 0), (True, 1)):
        recorder = TraceRecorder(tool_calls=flag)
        GenericFakeChatModel(messages=iter([call])).invoke("hi", {"callbacks": [recorder]})
        assert len(recorder.trace.messages) == expected
    assert recorder.trace.messages[0].text == '[{"total": "$4.2 million"}]'


def test_add_source() -> None:
    recorder = TraceRecorder()
    recorder.add_source("Plan year 2025 deductible: $1,500.", name="benefits.pdf")
    assert recorder.trace.events[0].label() == "input [0]"
    assert recorder.trace.events[0].name == "benefits.pdf"


def test_node_path() -> None:
    assert node_path({"langgraph_checkpoint_ns": "writer:1a|draft:2b"}) == "writer/draft"
    assert node_path({"langgraph_node": "agent"}) == "agent"
    assert node_path({}) is None


def test_to_text() -> None:
    assert to_text([{"type": "text", "text": "a"}, {"type": "tool_use", "id": "x"}]) == "a"
    assert to_text(AIMessage("hello")) == "hello"
    assert to_text({"n": 1, "doc": Document("body")}) == '{"n": 1, "doc": "body"}'


def test_skip_tag_leaves_a_model_call_out() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage("acme revenue 2024"), AIMessage("Hi.")]))
    recorder = TraceRecorder()
    config: Any = {"callbacks": [recorder]}
    model.with_config(tags=[TraceRecorder.SKIP_TAG]).invoke("queries?", config)
    model.invoke("answer?", config)
    assert [e.text for e in recorder.trace.messages] == ["Hi."]
