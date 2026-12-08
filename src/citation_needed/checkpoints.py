"""Build a trace after the fact from a graph's checkpoint history."""

from collections.abc import Iterable
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from citation_needed.capture import to_text
from citation_needed.trace import Event, EventKind, Trace


class _Snapshot(Protocol):
    @property
    def values(self) -> Any: ...
    @property
    def next(self) -> tuple[str, ...]: ...
    @property
    def metadata(self) -> Any: ...


class _Graph(Protocol):
    def get_state_history(self, config: Any) -> Iterable[Any]: ...


def trace_from_history(graph: _Graph, config: Any, *, key: str = "messages") -> Trace:
    """Rebuild a trace from the messages a checkpointed graph keeps in state.

    A message is credited to the node that ran just before the checkpoint where it first
    shows up. When nodes ran in parallel, the node is left blank. Only graphs that keep
    their messages in state under `key` can be read this way; for others, record the run
    with TraceRecorder.
    """
    snapshots: list[_Snapshot] = list(graph.get_state_history(config))
    snapshots.reverse()
    seen: set[str] = set()
    events: list[Event] = []
    ran: tuple[str, ...] = ()
    for snapshot in snapshots:
        values = snapshot.values if isinstance(snapshot.values, dict) else {}
        node = ran[0] if len(ran) == 1 and ran[0] != "__start__" else None
        step = (snapshot.metadata or {}).get("step")
        for message in values.get(key, []):
            if not isinstance(message, BaseMessage):
                continue
            ident = message.id or f"{type(message).__name__}:{to_text(message.content)}"
            if ident in seen:
                continue
            seen.add(ident)
            event = _event(len(events), message, node, step)
            if event is not None:
                events.append(event)
        ran = tuple(snapshot.next)
    return Trace(tuple(events))


def _event(seq: int, message: BaseMessage, node: str | None, step: int | None) -> Event | None:
    text = to_text(message.content)
    if not text.strip():
        return None
    if isinstance(message, AIMessage):
        return Event(seq, EventKind.MESSAGE, text, node=node, step=step, name=message.name)
    if isinstance(message, ToolMessage):
        return Event(seq, EventKind.TOOL, text, node=node, step=step, name=message.name)
    if isinstance(message, HumanMessage | SystemMessage):
        return Event(seq, EventKind.INPUT, text, name=message.name)
    return None


def trace_from_messages(messages: Iterable[Any], *, skip: Iterable[str] = ()) -> Trace:
    """A trace from a plain list of messages, in order, with no node information.

    Messages whose name is in skip are left out, so a gate's own feedback never counts as
    a source.
    """
    skipped = set(skip)
    events: list[Event] = []
    for message in messages:
        if not isinstance(message, BaseMessage) or (message.name and message.name in skipped):
            continue
        event = _event(len(events), message, None, None)
        if event is not None:
            events.append(event)
    return Trace(tuple(events))
