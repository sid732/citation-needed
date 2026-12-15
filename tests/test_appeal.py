import json
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from citation_needed import Trace, Verdict
from citation_needed.trace import EventKind
from examples.appeal.claude_cli import ChatClaudeCLI, ClaudeCLIError
from examples.appeal.run import run
from examples.appeal.search import BM25, search_chart, search_policy

DENIAL_REPORT = (
    "Plan: Northfield Senior Advantage (HMO). Member: Tien Marcela Hilll, member ID "
    "NSA-4471-0938. Claim number: 26-0927-55810. Date of service: September 21, 2026. "
    "Ordering practitioner: Dr. Otha Roberts.\n"
    "Items: E2103, 1 unit, billed $245.00. A4239, 3 units, billed $595.50.\n"
    "Reason: the records sent with this claim do not show that the member is insulin-treated "
    "or has a history of problematic hypoglycemia, so criterion 4 of L33822 is not met.\n"
    "Deadline: February 4, 2027. Address: Appeals Unit, P.O. Box 4420, Worcester, MA 01613."
)
CHART_REPORT = (
    "Humulin was first prescribed on 2016-08-15 by Dr. Margarita Abbott. Dr. Otha Roberts "
    "prescribed it again on 2026-06-22, 2026-07-13 and 2026-09-07. Dr. Otha Roberts saw her "
    "for a check up on 2026-09-07."
)
POLICY_REPORT = (
    'Criterion 4 is met when "The beneficiary is insulin-treated". Criterion 5 needs a visit '
    "within six (6) months prior to ordering the CGM."
)
LETTER = (
    "To the Appeals Unit, Northfield Senior Advantage (HMO):\n\n"
    "I am appealing the denial of claim 26-0927-55810 for Tien Marcela Hilll, member ID "
    "NSA-4471-0938. The notice says the records do not show that she is insulin-treated.\n\n"
    "Her record shows Humulin prescribed since 2016-08-15, most recently on 2026-09-07. "
    "{extra}I saw her for a check up on 2026-09-07. Under L33822, criterion 4 is met when "
    '"The beneficiary is insulin-treated".\n\n'
    "Dr. Otha Roberts"
)
BAD_LETTER = LETTER.format(extra="Her A1c was 9.1% at that visit. ")
GOOD_LETTER = LETTER.format(extra="")


def route(agent: str) -> str:
    return json.dumps({"next": agent, "instruction": f"Do the {agent} part."})


def script(*drafts: str) -> Iterator[AIMessage]:
    replies = [
        route("denial_reader"),
        DENIAL_REPORT,
        route("chart_agent"),
        json.dumps({"queries": ["insulin Humulin", "check up encounter"]}),
        CHART_REPORT,
        route("writer"),  # too early: the graph sends the remaining agent instead
        json.dumps({"queries": ["CGM coverage insulin-treated"]}),
        POLICY_REPORT,
        route("writer"),
        *drafts,
    ]
    return (AIMessage(r) for r in replies)


def test_appeal_graph_end_to_end(tmp_path: Path) -> None:
    model = GenericFakeChatModel(messages=script(BAD_LETTER, GOOD_LETTER))
    text, checks = run(model, tmp_path)

    assert text == GOOD_LETTER
    trace = Trace.read(tmp_path / "trace.jsonl")
    tools = [(e.node, e.name) for e in trace if e.kind is EventKind.TOOL]
    assert tools == [
        ("chart_agent", "search_chart"),
        ("chart_agent", "search_chart"),
        ("policy_agent", "search_policy"),
    ]
    drafts = [e for e in trace.messages if e.node == "writer"]
    assert len(drafts) == 2
    first = [c for c in checks if c.event.seq == drafts[0].seq]
    last = [c for c in checks if c.event.seq == drafts[1].seq]
    assert [(c.claim.text, c.verdict) for c in first if not c.verdict.ok] == [
        ("A1c", Verdict.FABRICATED),
        ("9.1%", Verdict.FABRICATED),
    ]
    assert last and all(c.verdict.ok for c in last)
    assert "9.1%" in (tmp_path / "report.html").read_text()
    assert (tmp_path / "letter.txt").read_text() == GOOD_LETTER + "\n"


def test_appeal_gate_asks_after_retries(tmp_path: Path) -> None:
    model = GenericFakeChatModel(messages=script(BAD_LETTER, BAD_LETTER, BAD_LETTER))
    asked: list[dict[str, Any]] = []

    def decide(payload: dict[str, Any]) -> str:
        asked.append(payload)
        return "drop"

    text, _ = run(model, tmp_path, decide=decide)
    assert [c["claim"] for c in asked[0]["claims"]] == ["A1c", "9.1%"]
    assert text == GOOD_LETTER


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
    usage = {"input_tokens": 3, "cache_read_input_tokens": 7, "output_tokens": 2}
    command = fake_claude(tmp_path, {"is_error": False, "result": "Hello.", "usage": usage})
    model = ChatClaudeCLI(command=command, model="sonnet")
    reply = model.invoke([SystemMessage("Be brief."), HumanMessage("Hi")])
    assert reply.text == "Hello."
    assert isinstance(reply, AIMessage) and reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] == 10
    assert reply.usage_metadata["output_tokens"] == 2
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
