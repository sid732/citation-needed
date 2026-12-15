"""A LangGraph node that stops unsourced claims before they move on."""

import re
from collections.abc import Iterable
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt

from citation_needed.capture import TraceRecorder, to_text
from citation_needed.checkpoints import trace_from_messages
from citation_needed.judge import Judge
from citation_needed.report import explain
from citation_needed.text import sentences
from citation_needed.trace import Event, Trace
from citation_needed.verdicts import ClaimCheck, Verdict, check_trace

GATE_NAME = "citation_gate"

DEFAULT_FAIL_ON = frozenset({Verdict.FABRICATED, Verdict.MUTATED, Verdict.LAUNDERED})


class GateNode(Protocol):
    def __call__(self, state: Any, config: RunnableConfig) -> Command[str]: ...


def citation_gate(
    agent: str,
    *,
    next: str,
    fail_on: Iterable[Verdict] = DEFAULT_FAIL_ON,
    max_retries: int = 2,
    ask_human: bool = True,
    output_key: str = "messages",
    feedback_key: str = "messages",
    retries_key: str = "citation_retries",
    judge: Judge | None = None,
) -> GateNode:
    """Build a node to put after `agent`. It checks the claims in the agent's latest message.

    If they all trace to a source, it goes to `next`. If not, it sends the agent back with
    the list of problem claims, up to max_retries times. After that it calls interrupt() so
    a person can resume the graph with "approve" (keep the text), "drop" (remove the
    sentences with problem claims) or {"edit": "new text"}. With ask_human=False it goes to
    `next` instead.

    The node reads the run from a TraceRecorder passed in the graph's callbacks. Without
    one, it reads the messages under output_key. The state needs an int field named
    retries_key, and output_key and feedback_key must name fields the agent writes and reads.
    """
    failing = frozenset(fail_on)

    def gate(state: Any, config: RunnableConfig) -> Command[str]:
        trace, target = _latest(state, config, agent, output_key)
        checks = check_trace(trace, judge=judge) if target else []
        problems = [
            c for c in checks if target and c.event.seq == target.seq and c.verdict in failing
        ]
        if not problems:
            return Command(goto=next, update={retries_key: 0})

        retries = int(state.get(retries_key) or 0)
        if retries < max_retries:
            feedback = _feedback(problems, feedback_key)
            return Command(goto=agent, update={retries_key: retries + 1, feedback_key: feedback})
        if not ask_human:
            return Command(goto=next, update={retries_key: 0})

        decision = interrupt(
            {
                "agent": agent,
                "text": target.text if target else "",
                "claims": [_problem(c) for c in problems],
                "options": ["approve", "drop", {"edit": "<new text>"}],
            }
        )
        update: dict[str, Any] = {retries_key: 0}
        current = state.get(output_key)
        if decision == "drop":
            update[output_key] = _replace(current, _drop(_text(current), problems))
        elif isinstance(decision, dict) and isinstance(decision.get("edit"), str):
            update[output_key] = _replace(current, decision["edit"])
        elif decision != "approve":
            raise ValueError(f'resume with "approve", "drop" or {{"edit": text}}, not {decision!r}')
        return Command(goto=next, update=update)

    gate.__name__ = f"citation_gate_{agent}"
    return gate


def _latest(
    state: Any, config: RunnableConfig, agent: str, output_key: str
) -> tuple[Trace, Event | None]:
    recorder = _recorder(config)
    if recorder is not None:
        trace = recorder.trace
        mine = [
            e for e in trace.messages if e.node == agent or (e.node or "").startswith(agent + "/")
        ]
        return trace, (mine[-1] if mine else None)
    messages = state.get(output_key)
    if not isinstance(messages, list):
        raise ValueError(
            f"citation_gate needs a TraceRecorder in the graph's callbacks, or a list of "
            f"messages under {output_key!r}"
        )
    trace = trace_from_messages(messages, skip=[GATE_NAME])
    return trace, (trace.messages[-1] if trace.messages else None)


def _recorder(config: RunnableConfig) -> TraceRecorder | None:
    callbacks = config.get("callbacks")
    handlers: Any = getattr(callbacks, "handlers", callbacks) or []
    for handler in handlers:
        if isinstance(handler, TraceRecorder):
            return handler
    return None


def _feedback(problems: list[ClaimCheck], key: str) -> Any:
    lines = [f'- "{c.claim.text}": {c.verdict}, {explain(c)}' for c in problems]
    text = (
        "Some claims in your last answer don't trace to a source:\n"
        + "\n".join(lines)
        + "\nFor each one, use the value your sources give, keep their hedge, or remove the claim."
        + " Reply with the whole revised answer only, with no notes about the changes."
    )
    if key == "messages":
        return [HumanMessage(text, name=GATE_NAME)]
    return text


def _problem(check: ClaimCheck) -> dict[str, str]:
    return {
        "claim": check.claim.text,
        "verdict": str(check.verdict),
        "why": explain(check),
        "sentence": check.claim.snippet,
    }


def _text(value: Any) -> str:
    if isinstance(value, list):
        last = next((m for m in reversed(value) if isinstance(m, AIMessage)), None)
        return to_text(last.content) if last else ""
    return to_text(value) if value is not None else ""


def _replace(current: Any, text: str) -> Any:
    if isinstance(current, list):
        last = next((m for m in reversed(current) if isinstance(m, AIMessage)), None)
        if last is None:
            return [AIMessage(text)]
        return [AIMessage(text, id=last.id, name=last.name)]
    if isinstance(current, BaseMessage):
        return AIMessage(text, id=current.id, name=current.name)
    return text


def _drop(text: str, problems: list[ClaimCheck]) -> str:
    """The text without the sentences that hold a problem claim. Line breaks are kept."""
    bad = [c.claim.text for c in problems]
    out: list[str] = []
    pos = 0
    for start, end in sentences(text):
        if any(b in text[start:end] for b in bad):
            out.append(text[pos:start])
            pos = end
    out.append(text[pos:])
    lines = [" ".join(line.split()) for line in "".join(out).splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
