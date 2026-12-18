"""Command-line entry point."""

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path

from citation_needed.html_report import render_html
from citation_needed.report import render_json, render_text
from citation_needed.trace import Trace, TraceFormatError
from citation_needed.verdicts import Verdict, check_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="citation-needed",
        description="Trace every claim in a LangGraph run back to its source.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('citation-needed')}"
    )
    commands = parser.add_subparsers(dest="command")

    check = commands.add_parser("check", help="check the claims in a recorded trace")
    check.add_argument("trace", help="trace file (.jsonl or .jsonl.gz) written by TraceRecorder")
    check.add_argument("--all", action="store_true", help="also list claims that check out")
    check.add_argument("--final", action="store_true", help="only report on the last agent message")
    check.add_argument("--json", action="store_true", help="print JSON instead of text")
    check.add_argument("--html", metavar="PATH", help="also write an HTML report to PATH")
    check.add_argument(
        "--fail-on",
        default="fabricated,mutated,laundered",
        metavar="VERDICTS",
        help="comma-separated verdicts that make the exit code 1, or 'none' "
        "(default: fabricated,mutated,laundered)",
    )

    args = parser.parse_args(argv)
    if args.command != "check":
        parser.print_help()
        return 0

    fail_on = _verdicts(args.fail_on, parser)
    try:
        trace = Trace.read(args.trace)
    except (OSError, TraceFormatError) as exc:
        print(f"citation-needed: {args.trace}: {exc}", file=sys.stderr)
        return 2

    checks = check_trace(trace)
    if args.html:
        Path(args.html).write_text(render_html(trace, checks, title=args.trace), encoding="utf-8")
        print(f"wrote {args.html}", file=sys.stderr)
    if args.final and trace.messages:
        last = trace.messages[-1].seq
        checks = [c for c in checks if c.event.seq == last]

    if args.json:
        sys.stdout.write(render_json(checks, title=args.trace))
    else:
        color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        sys.stdout.write(render_text(checks, title=args.trace, show_all=args.all, color=color))
    return 1 if any(c.verdict in fail_on for c in checks) else 0


def _verdicts(value: str, parser: argparse.ArgumentParser) -> set[Verdict]:
    if value.strip().lower() == "none":
        return set()
    names = [v.strip().lower() for v in value.split(",") if v.strip()]
    try:
        return {Verdict(name) for name in names}
    except ValueError:
        choices = ", ".join(v.value for v in Verdict)
        parser.error(f"--fail-on takes a list of: {choices}, or 'none'")
