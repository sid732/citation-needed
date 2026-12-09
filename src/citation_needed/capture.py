"""Record a LangGraph run as a trace, through LangChain callbacks."""

import json
import threading
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from citation_needed.trace import Event, EventKind, Trace


class TraceRecorder(BaseCallbackHandler):
    """Callback handler that writes down what every agent said and every tool returned.

        recorder = TraceRecorder()
        graph.invoke(inputs, {"callbacks": [recorder]})
        recorder.trace.write("run.jsonl")

    Set tool_calls=True to also record the arguments of tool calls a model makes with no
    text content. Turn it on when agents answer through structured output built on tool
    calling, so their answers are checked too.

    Model calls tagged SKIP_TAG are left out, for output that states nothing, like search
    queries: model.with_config(tags=[TraceRecorder.SKIP_TAG]).
    """

    SKIP_TAG = "citation-needed:skip"
    raise_error = False

    def __init__(self, *, tool_calls: bool = False) -> None:
        super().__init__()
        self.tool_calls = tool_calls
        self._events: list[Event] = []
        self._runs: dict[UUID, tuple[str | None, int | None, str | None]] = {}
        self._skipped: set[UUID] = set()
        self._lock = threading.Lock()

    @property
    def trace(self) -> Trace:
        with self._lock:
            return Trace(tuple(self._events))

    def add_source(self, text: str, *, name: str | None = None, node: str | None = None) -> None:
        """Record text the agents can read that didn't come through a tool, like a file."""
        self._add(EventKind.INPUT, text, node=node, name=name)

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            self._add(EventKind.INPUT, to_text(inputs))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if self.SKIP_TAG in (tags or []):
            self._skipped.add(run_id)
            return
        self._start(run_id, metadata, None)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if self.SKIP_TAG in (tags or []):
            self._skipped.add(run_id)
            return
        self._start(run_id, metadata, None)

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if run_id in self._skipped:
            self._skipped.discard(run_id)
            return
        node, step, _ = self._runs.pop(run_id, (None, None, None))
        for generations in response.generations:
            for generation in generations:
                name = None
                if isinstance(generation, ChatGeneration):
                    message = generation.message
                    name = message.name
                    text = to_text(message.content)
                    calls = getattr(message, "tool_calls", None)
                    if not text.strip() and self.tool_calls and calls:
                        text = json.dumps([call["args"] for call in calls], default=str)
                else:
                    text = generation.text
                self._add(EventKind.MESSAGE, text, node=node, step=step, name=name)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._runs.pop(run_id, None)
        self._skipped.discard(run_id)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(run_id, metadata, (serialized or {}).get("name") or kwargs.get("name"))

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        node, step, name = self._runs.pop(run_id, (None, None, None))
        name = name or kwargs.get("name")
        self._add(EventKind.TOOL, to_text(output), node=node, step=step, name=name)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(run_id, metadata, (serialized or {}).get("name") or kwargs.get("name"))

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        node, step, name = self._runs.pop(run_id, (None, None, None))
        text = "\n\n".join(doc.page_content for doc in documents)
        self._add(EventKind.RETRIEVER, text, node=node, step=step, name=name)

    def _start(self, run_id: UUID, metadata: dict[str, Any] | None, name: str | None) -> None:
        meta = metadata or {}
        self._runs[run_id] = (node_path(meta), meta.get("langgraph_step"), name)

    def _add(
        self,
        kind: EventKind,
        text: str,
        *,
        node: str | None = None,
        step: int | None = None,
        name: str | None = None,
    ) -> None:
        if not text.strip():
            return
        with self._lock:
            event = Event(len(self._events), kind, text, node=node, step=step, name=name)
            self._events.append(event)


def node_path(metadata: dict[str, Any]) -> str | None:
    """The node that produced a call, with its parent graphs: 'research/agent'."""
    namespace = metadata.get("langgraph_checkpoint_ns") or metadata.get("checkpoint_ns") or ""
    parts = [part.split(":", 1)[0] for part in str(namespace).split("|") if part]
    if parts:
        return "/".join(parts)
    node = metadata.get("langgraph_node")
    return str(node) if node else None


def to_text(value: Any) -> str:
    """Turn whatever a run passes around (messages, documents, state dicts) into text."""
    if isinstance(value, str):
        return value
    plain = _plain(value)
    return plain if isinstance(plain, str) else json.dumps(plain, ensure_ascii=False, default=str)


def _plain(value: Any) -> Any:
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    if isinstance(value, BaseMessage):
        return _plain(value.content)
    if isinstance(value, Document):
        return value.page_content
    if isinstance(value, list | tuple):
        if value and all(isinstance(v, dict) and "type" in v for v in value):
            return "".join(str(v.get("text", "")) for v in value if v["type"] == "text")
        items = [_plain(v) for v in value]
        if all(isinstance(v, str) for v in items):
            return "\n\n".join(v for v in items if v)
        return items
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    update = getattr(value, "update", None)
    if update is not None and not callable(update):
        return _plain(update)
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump())
    return str(value)
