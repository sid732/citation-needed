"""Run the appeal graph with the `claude` command-line tool and write the report.

    uv run python -m examples.appeal.run --out appeal-run

Writes trace.jsonl, report.html and letter.txt to the output directory.
"""

import argparse
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from citation_needed import ClaimCheck, ModelJudge, TraceRecorder, check_trace, render_html
from citation_needed.report import render_text

from .claude_cli import ChatClaudeCLI
from .graph import build_graph, letter
from .search import denial_notice


def run(
    model: BaseChatModel,
    out: Path,
    *,
    judge: BaseChatModel | None = None,
    decide: Callable[[dict[str, Any]], Any] | None = None,
    today: date | None = None,
) -> tuple[str, list[ClaimCheck]]:
    """Run the graph once, write the files, and return the letter and the checks.

    decide(payload) answers the gate when it stops for a person. By default it asks on
    the terminal. today is the letter date, by default the current date.
    """
    model_check = ModelJudge(judge) if judge is not None else None
    recorder = TraceRecorder()
    graph = build_graph(model, checkpointer=InMemorySaver(), judge=model_check)
    config: Any = {"configurable": {"thread_id": "appeal"}, "callbacks": [recorder]}
    day = today or date.today()
    inputs = {"denial": denial_notice(), "today": f"{day:%B} {day.day}, {day.year}"}
    state = graph.invoke(inputs, config)
    while state.get("__interrupt__"):
        payload = state["__interrupt__"][0].value
        state = graph.invoke(Command(resume=(decide or _ask)(payload)), config)

    trace = recorder.trace
    checks = check_trace(trace, judge=model_check)
    text = letter(state)
    out.mkdir(parents=True, exist_ok=True)
    trace.write(out / "trace.jsonl")
    (out / "report.html").write_text(render_html(trace, checks, title="Appeal letter"))
    (out / "letter.txt").write_text(text + "\n")
    return text, checks


def _ask(payload: dict[str, Any]) -> Any:
    print("\nThe gate stopped the letter. Claims without a source:", file=sys.stderr)
    for claim in payload["claims"]:
        print(f'  {claim["verdict"]:<11} "{claim["claim"]}": {claim["why"]}', file=sys.stderr)
    if not sys.stdin.isatty():
        print("No terminal to ask, so dropping those sentences.", file=sys.stderr)
        return "drop"
    while True:
        answer = input("approve, drop, or edit? ").strip().lower()
        if answer in ("approve", "drop"):
            return answer
        if answer == "edit":
            print("Paste the new letter, then an empty line:", file=sys.stderr)
            lines = iter(input, "")
            return {"edit": "\n".join(lines)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m examples.appeal.run", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("appeal-run"), help="output directory")
    parser.add_argument("--model", help="model for the agents, passed to claude --model")
    parser.add_argument("--config-dir", help="CLAUDE_CONFIG_DIR for the claude tool")
    parser.add_argument("--judge", metavar="MODEL", help="also run the model check with MODEL")
    args = parser.parse_args(argv)

    model = ChatClaudeCLI(model=args.model, config_dir=args.config_dir)
    judge = ChatClaudeCLI(model=args.judge, config_dir=args.config_dir) if args.judge else None
    text, checks = run(model, args.out, judge=judge)
    drafts = [c.event.seq for c in checks if c.event.node == "writer"]
    final = [c for c in checks if c.event.seq == max(drafts, default=-1)]
    print(text)
    print()
    print(render_text(final, title="final letter"), end="")
    print(f"wrote trace.jsonl, report.html and letter.txt to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
