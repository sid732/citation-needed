import json
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from examples.appeal.claude_cli import ChatClaudeCLI, ClaudeCLIError
from examples.appeal.search import BM25, search_chart, search_policy


def test_bm25_ranks_matching_documents_first() -> None:
    index = BM25(["red apples", "green pears and green apples", "blue sky"])
    assert index.search("green apples", 5) == [1, 0]
    assert index.search("violet", 5) == []


def test_search_tools() -> None:
    chart = json.loads(search_chart.invoke({"query": "insulin Humulin"}))
    humulin = [r for r in chart if r["resourceType"] == "MedicationRequest"]
    assert [r["authoredOn"] for r in humulin][:1] == ["2016-08-15"]
    policy = search_policy.invoke({"query": "CGM initial coverage insulin-treated"})
    assert "LCD L33822: Glucose Monitors, Continuous glucose monitors (CGMs)" in policy
    assert "The beneficiary is insulin-treated" in policy


def fake_claude(tmp_path: Path, reply: dict[str, Any]) -> str:
    log = tmp_path / "call.json"
    path = tmp_path / "claude"
    path.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"json.dump({{'argv': sys.argv[1:], 'stdin': sys.stdin.read()}}, open({str(log)!r}, 'w'))\n"
        f"print({json.dumps(json.dumps(reply))})\n"
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def test_claude_cli_model(tmp_path: Path) -> None:
    command = fake_claude(tmp_path, {"is_error": False, "result": "Hello."})
    model = ChatClaudeCLI(command=command, model="sonnet")
    reply = model.invoke([SystemMessage("Be brief."), HumanMessage("Hi")])
    assert reply.text == "Hello."
    call = json.loads((tmp_path / "call.json").read_text())
    assert call["stdin"] == "Hi"
    argv = call["argv"]
    assert argv[argv.index("--system-prompt") + 1] == "Be brief."
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""


def test_claude_cli_structured_output(tmp_path: Path) -> None:
    reply = {"is_error": False, "result": "{}", "structured_output": {"next": "writer"}}
    model = ChatClaudeCLI(command=fake_claude(tmp_path, reply))
    schema = {"type": "object"}
    message = model.bind(json_schema=schema).invoke(
        [HumanMessage("Route."), AIMessage("ok"), HumanMessage("Again.")]
    )
    assert json.loads(message.text) == {"next": "writer"}
    call = json.loads((tmp_path / "call.json").read_text())
    assert json.loads(call["argv"][call["argv"].index("--json-schema") + 1]) == schema
    assert call["stdin"] == "[user]\nRoute.\n\n[assistant]\nok\n\n[user]\nAgain."


def test_claude_cli_errors(tmp_path: Path) -> None:
    model = ChatClaudeCLI(command=fake_claude(tmp_path, {"is_error": True, "result": "No login"}))
    with pytest.raises(ClaudeCLIError, match="No login"):
        model.invoke("Hi")
