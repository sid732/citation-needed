"""A research graph with subagents, the second target of the studies.

A lead agent splits the question into sub-questions. A researcher subagent answers each one
from a search over the closed corpus, and a writer answers the question from the
researchers' notes, without the raw search results. A citation gate can sit after the
writer.

As in the appeal demo, tools are called in graph code and structured output comes from a
bound JSON schema, so any chat model works, tool calling or not.
"""

import operator
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from citation_needed import citation_gate
from citation_needed.gate import GATE_NAME
from examples.appeal.graph import Queries, ask

from .search import search_corpus


class Plan(BaseModel):
    subquestions: list[str] = Field(min_length=1, max_length=3)


class State(TypedDict, total=False):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    subquestions: list[str]
    answered: Annotated[int, operator.add]
    citation_retries: int


class Node(Protocol):
    def __call__(self, state: State) -> Any: ...


LEAD = """You lead a small research team. Split the question into two or three
sub-questions that a researcher can look up on their own in a library of health and
medicine articles. Each sub-question must make sense without the others."""

SEARCHER = """You search a library of health and medicine articles: Wikipedia, MedlinePlus
and FDA drug labels. Return two or three short keyword queries for the search tool."""

RESEARCHER = """You answer one research question from search results. Use only the results
below. Give each fact with its number, date or name exactly as the result gives it, and
name the article it comes from. If the results don't answer the question, say so. Plain
text, under 200 words, no preamble."""

WRITER = """You answer a question from your researchers' notes. Use only facts from the
notes, with numbers, dates and names exactly as the notes give them, and keep any hedge the
notes use. Do not add facts of your own. Under 250 words, plain text. Reply with the
answer only. If you get feedback on a draft, reply with the whole revised answer, and
nothing about what you changed."""


def build_graph(
    model: BaseChatModel, *, gate: bool = False, checkpointer: Any = None, **options: Any
) -> Any:
    """Compile the research graph. With gate=True a citation gate checks the writer, and
    extra keyword arguments go to citation_gate.
    """
    graph = StateGraph(State)
    graph.add_node("lead", _lead(model))
    graph.add_node("researcher", _researcher(model))
    graph.add_node("writer", _writer(model))
    graph.add_edge(START, "lead")
    graph.add_edge("lead", "researcher")
    graph.add_conditional_edges("researcher", _next_after_research, ["researcher", "writer"])
    if gate:
        graph.add_node("citation_gate", citation_gate("writer", next=END, **options))
        graph.add_edge("writer", "citation_gate")
    else:
        graph.add_edge("writer", END)
    return graph.compile(checkpointer=checkpointer)


def answer(state: dict[str, Any]) -> str:
    """The writer's last draft."""
    drafts = [m for m in state.get("messages", []) if m.name == "writer"]
    return drafts[-1].text if drafts else ""


def notes(state: State) -> str:
    blocks = [
        f"Notes on: {question}\n{m.text}"
        for question, m in zip(
            state.get("subquestions", []),
            [m for m in state.get("messages", []) if m.name == "researcher"],
            strict=False,
        )
    ]
    return "\n\n".join(blocks)


def _lead(model: BaseChatModel) -> Node:
    def lead(state: State) -> dict[str, Any]:
        messages = [SystemMessage(LEAD), HumanMessage(state["question"])]
        plan = ask(model, Plan, messages, record=False)
        return {"subquestions": plan.subquestions[:3]}

    return lead


def _researcher(model: BaseChatModel) -> Node:
    def researcher(state: State) -> dict[str, Any]:
        question = state["subquestions"][state.get("answered", 0)]
        prompt = [SystemMessage(SEARCHER), HumanMessage(question)]
        queries = ask(model, Queries, prompt, record=False)
        results = [f"Query: {q}\n{search_corpus.invoke({'query': q})}" for q in queries.queries[:3]]
        found = f"Question: {question}\n\nSearch results:\n\n" + "\n\n".join(results)
        reply = model.invoke([SystemMessage(RESEARCHER), HumanMessage(found)])
        return {"messages": [AIMessage(reply.text, name="researcher")], "answered": 1}

    return researcher


def _next_after_research(state: State) -> str:
    return "researcher" if state.get("answered", 0) < len(state["subquestions"]) else "writer"


def _writer(model: BaseChatModel) -> Node:
    def writer(state: State) -> dict[str, Any]:
        brief = f"Question: {state['question']}\n\n{notes(state)}"
        messages: list[BaseMessage] = [SystemMessage(WRITER), HumanMessage(brief)]
        for m in state.get("messages", []):
            if m.name == "writer":
                messages.append(AIMessage(m.text))
            elif m.name == GATE_NAME:
                messages.append(HumanMessage(m.text))
        reply = model.invoke(messages)
        return {"messages": [AIMessage(reply.text, name="writer")]}

    return writer
