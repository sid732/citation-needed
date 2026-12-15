"""A supervisor and four agents that write an appeal for a denied claim.

The supervisor picks the next agent. denial_reader reads the denial notice, chart_agent
searches the patient's record, policy_agent searches the coverage policy, and writer
drafts the letter from their reports. A citation gate checks the letter before it leaves.

Agents call their tools in graph code and get structured output by binding a JSON
schema, so any chat model works, including ones without tool calling.
"""

import operator
import re
from typing import Annotated, Any, Literal, Protocol, TypedDict, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from citation_needed import TraceRecorder, citation_gate
from citation_needed.gate import GATE_NAME

from .search import search_chart, search_policy

AGENTS = ("denial_reader", "chart_agent", "policy_agent")

T = TypeVar("T", bound=BaseModel)


class Route(BaseModel):
    next: Literal["denial_reader", "chart_agent", "policy_agent", "writer"]
    instruction: str = Field(description="One sentence telling that agent what to do.")


class Queries(BaseModel):
    queries: list[str] = Field(description="Two to four short search queries.")


class Node(Protocol):
    def __call__(self, state: "State") -> Any: ...


class State(TypedDict, total=False):
    denial: str
    today: str
    messages: Annotated[list[AnyMessage], add_messages]
    reported: Annotated[list[str], operator.add]
    instruction: str
    citation_retries: int


SUPERVISOR = """You run a small team that writes an appeal for a denied Medicare Advantage claim.
The team:
- denial_reader reads the denial notice.
- chart_agent searches the patient's medical record.
- policy_agent searches the coverage policy.
- writer drafts the appeal letter from the others' reports.
Pick the agent that should work next and give it a one-sentence instruction. Each of the
first three agents reports once. Send the writer only after all three have reported."""

DENIAL_READER = """You read a claim denial notice. Report, using the notice's own words and
numbers: the plan, the member and member ID, the claim number, the date of service, the
ordering practitioner, each item with its code, units and billed amount, the reason for
the denial, and the appeal deadline and address. Plain text, no preamble."""

SEARCHER = """You search {what} to answer an instruction. Return two to four short keyword
queries for the search tool."""

CHART_AGENT = """You report what the patient's medical record shows, for an appeal of a
denied claim. Use only the search results below. Give each fact with its date and the
record entry it comes from. If the record does not show something, say so. Plain text,
no preamble."""

POLICY_AGENT = """You report what the coverage policy requires, for an appeal of a denied
claim. Use only the policy sections below, and quote the criteria that apply word for
word with their numbers. Plain text, no preamble."""

WRITER = """You write an appeal letter from the ordering practitioner to the health plan's
appeals unit. Use only facts from the team's reports. Keep every date, code, amount and
name exactly as the reports give them, and do not add facts of your own. Address the
reason for the denial point by point against the policy criteria. Date the letter with
the date you are given. Under 350 words, plain text, no placeholders. Reply with the letter
only: no notes before or after it. If you get feedback on a draft, reply with the whole
revised letter, and nothing about what you changed."""


def build_graph(model: BaseChatModel, *, checkpointer: Any = None, **gate: Any) -> Any:
    """Compile the appeal graph. Extra keyword arguments go to citation_gate."""
    graph = StateGraph(State)
    graph.add_node("supervisor", _supervisor(model), destinations=(*AGENTS, "writer"))
    graph.add_node("denial_reader", _denial_reader(model))
    graph.add_node("chart_agent", _searcher(model, "chart_agent", search_chart, CHART_AGENT))
    graph.add_node("policy_agent", _searcher(model, "policy_agent", search_policy, POLICY_AGENT))
    graph.add_node("writer", _writer(model))
    graph.add_node("citation_gate", citation_gate("writer", next=END, **gate))
    graph.add_edge(START, "supervisor")
    for agent in AGENTS:
        graph.add_edge(agent, "supervisor")
    graph.add_edge("writer", "citation_gate")
    return graph.compile(checkpointer=checkpointer)


def ask(
    model: BaseChatModel, schema: type[T], messages: list[BaseMessage], *, record: bool = True
) -> T:
    """Structured output by binding a JSON schema, parsed from the reply's text.

    With record=False the reply is left out of the trace, for replies that state nothing.
    """
    bound = model.bind(json_schema=schema.model_json_schema())
    tags = [] if record else [TraceRecorder.SKIP_TAG]
    reply = bound.with_config(tags=tags).invoke(messages)
    text = reply.text.strip()
    found = re.search(r"\{.*\}", text, re.DOTALL)
    return schema.model_validate_json(found.group(0) if found else text)


def reports(state: State) -> str:
    """The agents' reports so far, one block each."""
    blocks = [
        f"Report from {m.name}:\n{m.text}"
        for m in state.get("messages", [])
        if isinstance(m, AIMessage) and m.name in AGENTS
    ]
    return "\n\n".join(blocks)


def _supervisor(model: BaseChatModel) -> Node:
    def supervisor(state: State) -> Command[str]:
        done = state.get("reported", [])
        status = ", ".join(done) if done else "nobody yet"
        prompt = f"Reported so far: {status}.\n\n{reports(state)}".strip()
        route = ask(model, Route, [SystemMessage(SUPERVISOR), HumanMessage(prompt)])
        target: str = route.next
        if target in done or (target == "writer" and len(done) < len(AGENTS)):
            target = next((a for a in AGENTS if a not in done), "writer")
        return Command(goto=target, update={"instruction": route.instruction})

    return supervisor


def _denial_reader(model: BaseChatModel) -> Node:
    def denial_reader(state: State) -> dict[str, Any]:
        prompt = f"{state.get('instruction', '')}\n\nDenial notice:\n{state['denial']}"
        reply = model.invoke([SystemMessage(DENIAL_READER), HumanMessage(prompt)])
        return _report("denial_reader", reply.text)

    return denial_reader


def _searcher(model: BaseChatModel, name: str, tool: BaseTool, instructions: str) -> Node:
    what = "a patient's medical record" if tool is search_chart else "a coverage policy"

    def searcher(state: State) -> dict[str, Any]:
        task = f"{state.get('instruction', '')}\n\n{reports(state)}".strip()
        prompt = [SystemMessage(SEARCHER.format(what=what)), HumanMessage(task)]
        queries = ask(model, Queries, prompt, record=False)
        results = [f"Query: {q}\n{tool.invoke({'query': q})}" for q in queries.queries[:4]]
        found = f"{task}\n\nSearch results:\n\n" + "\n\n".join(results)
        reply = model.invoke([SystemMessage(instructions), HumanMessage(found)])
        return _report(name, reply.text)

    searcher.__name__ = name
    return searcher


def _writer(model: BaseChatModel) -> Node:
    def writer(state: State) -> dict[str, Any]:
        brief = f"Letter date: {state.get('today', '')}\n\n{reports(state)}"
        messages: list[BaseMessage] = [SystemMessage(WRITER), HumanMessage(brief)]
        for m in state.get("messages", []):
            if m.name == "writer":
                messages.append(AIMessage(m.text))
            elif m.name == GATE_NAME:
                messages.append(HumanMessage(m.text))
        reply = model.invoke(messages)
        return {"messages": [AIMessage(reply.text, name="writer")]}

    return writer


def _report(name: str, text: str) -> dict[str, Any]:
    return {"messages": [AIMessage(text, name=name)], "reported": [name]}


def letter(state: dict[str, Any]) -> str:
    """The writer's last draft."""
    drafts = [m for m in state.get("messages", []) if m.name == "writer"]
    return drafts[-1].text if drafts else ""
