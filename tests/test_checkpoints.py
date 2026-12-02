from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from citation_needed.checkpoints import trace_from_history
from citation_needed.trace import EventKind
from citation_needed.verdicts import Verdict, check_trace


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def researcher(state: State) -> dict[str, Any]:
    call = {"name": "search", "args": {"q": "acme"}, "id": "c1"}
    return {
        "messages": [
            AIMessage("", tool_calls=[call]),
            ToolMessage("Acme revenue grew 13% in 2024.", tool_call_id="c1", name="search"),
            AIMessage("Acme revenue grew 13%."),
        ]
    }


def writer(state: State) -> dict[str, Any]:
    return {"messages": [AIMessage("Acme's revenue grew 31%.")]}


def test_rebuilds_the_trace_from_state_history() -> None:
    graph = StateGraph(State)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", END)
    app = graph.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "1"}}
    app.invoke({"messages": [HumanMessage("Brief me on Acme.")]}, config)

    trace = trace_from_history(app, config)
    assert [(e.kind, e.node, e.name) for e in trace] == [
        (EventKind.INPUT, None, None),
        (EventKind.TOOL, "researcher", "search"),
        (EventKind.MESSAGE, "researcher", None),
        (EventKind.MESSAGE, "writer", None),
    ]
    verdicts = [(c.event.node, c.claim.text, c.verdict) for c in check_trace(trace)]
    assert ("writer", "31%", Verdict.MUTATED) in verdicts
    assert ("researcher", "13%", Verdict.GROUNDED) in verdicts
