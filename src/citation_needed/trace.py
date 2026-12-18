"""The trace of a run: what each agent said and what each tool returned, in order."""

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Self

FORMAT = "citation-needed-trace"
VERSION = 1


class TraceFormatError(ValueError):
    pass


class EventKind(StrEnum):
    INPUT = "input"
    TOOL = "tool"
    RETRIEVER = "retriever"
    MESSAGE = "message"


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    kind: EventKind
    text: str
    node: str | None = None
    step: int | None = None
    name: str | None = None

    @property
    def is_source(self) -> bool:
        """True for anything the agents read rather than wrote."""
        return self.kind is not EventKind.MESSAGE

    def label(self) -> str:
        if self.kind is EventKind.MESSAGE:
            who = self.node or self.name or "agent"
        elif self.kind is EventKind.INPUT:
            who = "input"
        else:
            who = f"{self.kind} {self.name}" if self.name else str(self.kind)
        return f"{who} [{self.seq}]"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"seq": self.seq, "kind": str(self.kind)}
        for key in ("node", "step", "name"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        data["text"] = self.text
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        try:
            return cls(
                seq=int(data["seq"]),
                kind=EventKind(data["kind"]),
                text=str(data["text"]),
                node=data.get("node"),
                step=data.get("step"),
                name=data.get("name"),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise TraceFormatError(f"bad event: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Trace:
    events: tuple[Event, ...]

    @classmethod
    def of(cls, events: Iterable[Event]) -> Self:
        return cls(tuple(sorted(events, key=lambda e: e.seq)))

    def __iter__(self) -> Iterator[Event]:
        return iter(self.events)

    def __len__(self) -> int:
        return len(self.events)

    @property
    def messages(self) -> list[Event]:
        return [e for e in self.events if e.kind is EventKind.MESSAGE]

    def dumps(self) -> str:
        lines = [json.dumps({"format": FORMAT, "version": VERSION})]
        lines.extend(json.dumps(e.to_dict(), ensure_ascii=False) for e in self.events)
        return "\n".join(lines) + "\n"

    @classmethod
    def loads(cls, text: str) -> Self:
        lines = [line for line in text.splitlines() if line.strip()]
        if not lines:
            raise TraceFormatError("empty trace")
        try:
            header = json.loads(lines[0])
            rows = [json.loads(line) for line in lines[1:]]
        except json.JSONDecodeError as exc:
            raise TraceFormatError(f"line {exc.lineno}: {exc.msg}") from exc
        if not isinstance(header, dict) or header.get("format") != FORMAT:
            raise TraceFormatError("not a citation-needed trace (missing header line)")
        if header.get("version") != VERSION:
            raise TraceFormatError(f"unsupported trace version {header.get('version')!r}")
        return cls.of(Event.from_dict(row) for row in rows)

    def write(self, path: str | Path) -> None:
        """Write the trace as JSON lines, gzipped when the name ends in .gz."""
        path = Path(path)
        data = self.dumps().encode("utf-8")
        if path.suffix == ".gz":
            data = gzip.compress(data, mtime=0)
        path.write_bytes(data)

    @classmethod
    def read(cls, path: str | Path) -> Self:
        path = Path(path)
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        return cls.loads(data.decode("utf-8"))
