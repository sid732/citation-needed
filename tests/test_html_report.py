import re
from pathlib import Path

import pytest

from citation_needed.cli import main
from citation_needed.html_report import render_html
from citation_needed.trace import Event, EventKind, Trace
from citation_needed.verdicts import check_trace

FIXTURE = Path(__file__).parent / "fixtures" / "board_brief.jsonl"


def html_for(*events: Event) -> str:
    trace = Trace.of(events)
    return render_html(trace, check_trace(trace), title="run.jsonl")


def test_sentences_are_colored_by_their_worst_claim() -> None:
    page = html_for(
        Event(0, EventKind.TOOL, "Revenue grew 13% in 2024.", name="search"),
        Event(1, EventKind.MESSAGE, "Revenue grew 13% in 2024. It holds 40% share.", node="writer"),
    )
    final = page[page.index("Final answer") :]
    assert '<span class="s s-ok">Revenue grew <mark class="ok"' in final
    assert re.search(r'<span class="s s-bad">It holds <mark class="bad"[^>]*>', final)
    assert '<sup class="cn">[citation needed]</sup>' in final


def test_claims_link_to_their_sources() -> None:
    page = html_for(
        Event(0, EventKind.TOOL, "Revenue grew 13% in 2024.", name="search"),
        Event(1, EventKind.MESSAGE, "Revenue grew 13% in 2024.", node="writer"),
    )
    assert '<a href="#e0-13">tool search [0]</a>' in page
    assert '<mark id="e0-13">13%</mark>' in page


def test_text_is_escaped() -> None:
    page = html_for(Event(0, EventKind.MESSAGE, "<script>alert(1)</script> costs $40.", node="w"))
    assert "<script>alert(" not in page
    assert "&lt;script&gt;alert(" in page


def test_no_messages() -> None:
    page = html_for(Event(0, EventKind.TOOL, "Revenue grew 13%.", name="search"))
    assert "The trace has no agent messages." in page


def test_dark_mode_and_viewport() -> None:
    page = html_for(Event(0, EventKind.MESSAGE, "Hello.", node="w"))
    assert '<meta name="viewport"' in page
    assert "prefers-color-scheme: dark" in page


def test_cli_writes_html(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "report.html"
    main(["check", str(FIXTURE), "--html", str(out), "--final"])
    page = out.read_text()
    assert "Earlier agent messages (1)" in page
    assert "Dana Whitfeld" in page
    assert f"wrote {out}" in capsys.readouterr().err
