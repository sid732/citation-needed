import json
from pathlib import Path

import pytest

from citation_needed.cli import main

FIXTURE = str(Path(__file__).parent / "fixtures" / "board_brief.jsonl")


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("citation-needed ")


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: citation-needed" in capsys.readouterr().out


def test_check_reports_problems_and_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", FIXTURE]) == 1
    out = capsys.readouterr().out
    assert 'tool web_search [1] says "13%" (digits swapped)' in out
    assert "[citation needed], first appeared in researcher [2]" in out
    assert "Marco Bellini" in out
    assert "grounded  " not in out
    assert out.rstrip().endswith(
        "8 grounded, 0 relayed, 0 computed, 0 laundered, 3 mutated, 3 fabricated"
    )


def test_check_all_lists_grounded_claims(capsys: pytest.CaptureFixture[str]) -> None:
    main(["check", FIXTURE, "--all"])
    assert "from tool web_search [1]" in capsys.readouterr().out


def test_fail_on(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", FIXTURE, "--fail-on", "none"]) == 0
    assert main(["check", FIXTURE, "--fail-on", "relayed"]) == 0
    assert main(["check", FIXTURE, "--fail-on", "mutated"]) == 1
    with pytest.raises(SystemExit) as exc:
        main(["check", FIXTURE, "--fail-on", "wrong"])
    assert exc.value.code == 2


def test_final_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    main(["check", FIXTURE, "--final", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert {c["event"] for c in data["claims"]} == {3}
    assert data["summary"]["fabricated"] == 2
    bellini = next(c for c in data["claims"] if "Bellini" in c["text"])
    assert bellini["verdict"] == "fabricated"
    assert bellini["source"] is None


def test_missing_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["check", str(tmp_path / "nope.jsonl")]) == 2
    assert "nope.jsonl" in capsys.readouterr().err
