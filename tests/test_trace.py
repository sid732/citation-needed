from pathlib import Path

import pytest

from citation_needed.trace import Event, EventKind, Trace, TraceFormatError


def test_round_trip(tmp_path: Path) -> None:
    trace = Trace.of(
        [
            Event(1, EventKind.MESSAGE, "Revenue grew 13%.", node="analyst", step=2),
            Event(0, EventKind.TOOL, "Revenue grew 13% in 2024.", node="analyst", name="search"),
        ]
    )
    path = tmp_path / "run.jsonl"
    trace.write(path)
    assert Trace.read(path) == trace
    assert [e.seq for e in trace] == [0, 1]


def test_gzipped_round_trip(tmp_path: Path) -> None:
    trace = Trace.of([Event(0, EventKind.TOOL, "Revenue grew 13% in 2024.", name="search")])
    path = tmp_path / "run.jsonl.gz"
    trace.write(path)
    assert path.read_bytes()[:2] == b"\x1f\x8b"
    assert Trace.read(path) == trace


def test_optional_fields_are_left_out() -> None:
    line = Trace.of([Event(0, EventKind.INPUT, "hi")]).dumps().splitlines()[1]
    assert line == '{"seq": 0, "kind": "input", "text": "hi"}'


def test_labels() -> None:
    assert Event(3, EventKind.MESSAGE, "x", node="writer").label() == "writer [3]"
    assert Event(1, EventKind.TOOL, "x", name="search").label() == "tool search [1]"
    assert Event(0, EventKind.INPUT, "x").label() == "input [0]"


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", "empty trace"),
        ('{"seq": 0}\n', "missing header"),
        ('{"format": "citation-needed-trace", "version": 9}\n', "unsupported trace version 9"),
        ('{"format": "citation-needed-trace", "version": 1}\n{"seq": 0}\n', "bad event"),
        ('{"format": "citation-needed-trace", "version": 1}\nnot json\n', "line 1"),
    ],
)
def test_bad_traces(text: str, error: str) -> None:
    with pytest.raises(TraceFormatError, match=error):
        Trace.loads(text)
