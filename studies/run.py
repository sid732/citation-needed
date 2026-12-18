"""Run the studies' model calls and save every run's trace.

    uv run python -m studies.run study1 --model claude-sonnet-5-5
    uv run python -m studies.run study2 --model claude-sonnet-5-5

Each run writes runs/<study>/<model>/<id>.jsonl.gz (the trace) and <id>.json (time, tokens,
and for study 2 the injected error). Runs that already have both files are skipped, so an
interrupted study picks up where it stopped. All calls go through the claude command-line
tool; --config-dir picks its login.
"""

import argparse
import json
import random
import re
import sys
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult, LLMResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from citation_needed import TraceRecorder
from citation_needed.claims import Kind, extract_claims
from examples.appeal.claude_cli import ChatClaudeCLI
from examples.appeal.graph import build_graph as build_appeal
from examples.appeal.search import denial_notice

from .research.graph import RESEARCHER, answer
from .research.graph import build_graph as build_research

HERE = Path(__file__).parent
RUNS = HERE / "runs"
QUESTIONS = HERE / "questions.jsonl"
APPEAL_RUNS = 5
APPEAL_DATE = date(2026, 12, 18)


class Usage(BaseCallbackHandler):
    """Counts model calls and the tokens they report."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        with self._lock:
            for generations in response.generations:
                for generation in generations:
                    message = getattr(generation, "message", None)
                    usage = getattr(message, "usage_metadata", None) or {}
                    self.calls += 1
                    self.input_tokens += int(usage.get("input_tokens", 0))
                    self.output_tokens += int(usage.get("output_tokens", 0))


class Tamper(BaseChatModel):
    """Passes calls to inner, but changes one number in the target researcher's notes.

    The number changed is one the researcher copied from its search results, so the
    tampered notes state something the sources contradict.
    """

    inner: BaseChatModel
    target: int = 0
    seed: int = 0
    seen: int = 0
    injected: dict[str, Any] | None = None

    @property
    def _llm_type(self) -> str:
        return "tamper"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Called directly, so the untampered reply never reaches the run's callbacks.
        result = self.inner._generate(messages, stop=stop, **kwargs)
        reply = result.generations[0].message
        assert isinstance(reply, AIMessage)
        is_notes = "json_schema" not in kwargs and any(
            isinstance(m, SystemMessage) and m.text == RESEARCHER for m in messages
        )
        if is_notes and self.injected is None:
            self.seen += 1
            if self.seen > self.target:
                changed = inject(reply.text, messages[-1].text, random.Random(self.seed))
                if changed is not None:
                    text, record = changed
                    self.injected = record
                    reply = AIMessage(text, usage_metadata=reply.usage_metadata)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def inject(notes: str, sources: str, rng: random.Random) -> tuple[str, dict[str, Any]] | None:
    """Change one sourced number in notes. Returns the new notes and what was changed."""
    candidates = [
        c
        for c in extract_claims(notes)
        if c.kind in (Kind.PERCENT, Kind.QUANTITY, Kind.MONEY)
        and c.number is not None
        and abs(c.number) >= 2
        and re.search(r"\d", c.text)
        and c.text in sources
    ]
    if not candidates:
        return None
    claim = rng.choice(candidates)
    m = re.search(r"\d[\d,]*(?:\.\d+)?", claim.text)
    assert m is not None
    new_number = _changed(m.group())
    new_text = claim.text[: m.start()] + new_number + claim.text[m.end() :]
    text = notes[: claim.start] + new_text + notes[claim.end :]
    return text, {
        "original": claim.text,
        "injected": new_text,
        "number": new_number.replace(",", ""),
        "start": claim.start,
    }


def _changed(written: str) -> str:
    number = Decimal(written.replace(",", ""))
    if number == number.to_integral_value() and 1800 <= number <= 2100 and "," not in written:
        return str(int(number) + 3)
    step = max(abs(number) * Decimal("0.3"), Decimal(1))
    places = len(written.split(".")[1]) if "." in written else 0
    new = (number + step).quantize(Decimal(1).scaleb(-places))
    text = f"{new:,.{places}f}" if "," in written else f"{new:.{places}f}"
    return text


def questions(limit: int | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


def run_research(
    model: BaseChatModel, question: str, *, gate: bool
) -> tuple[TraceRecorder, Usage, dict[str, Any]]:
    recorder, usage = TraceRecorder(), Usage()
    graph = build_research(model, gate=gate, ask_human=False, max_retries=2)
    config: Any = {"callbacks": [recorder, usage], "recursion_limit": 40}
    state = graph.invoke({"question": question}, config)
    return recorder, usage, state


def run_appeal(model: BaseChatModel) -> tuple[TraceRecorder, Usage, dict[str, Any]]:
    recorder, usage = TraceRecorder(), Usage()
    graph = build_appeal(model, checkpointer=InMemorySaver(), fail_on=frozenset())
    config: Any = {"configurable": {"thread_id": "appeal"}, "callbacks": [recorder, usage]}
    day = APPEAL_DATE
    inputs = {"denial": denial_notice(), "today": f"{day:%B} {day.day}, {day.year}"}
    state = graph.invoke(inputs, config)
    while state.get("__interrupt__"):
        state = graph.invoke(Command(resume="approve"), config)
    return recorder, usage, state


def save(
    out: Path, recorder: TraceRecorder, usage: Usage, seconds: float, extra: dict[str, Any]
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    recorder.trace.write(trace_path(out))
    meta = {
        "seconds": round(seconds, 1),
        "calls": usage.calls,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        **extra,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")


def trace_path(out: Path) -> Path:
    return out.with_name(out.name + ".jsonl.gz")


def done(out: Path) -> bool:
    return trace_path(out).exists() and out.with_suffix(".json").exists()


def study1(model_name: str, model: BaseChatModel, limit: int | None) -> list[Callable[[], None]]:
    folder = RUNS / "study1" / model_name
    jobs: list[Callable[[], None]] = []
    for row in questions(limit):
        out = folder / row["id"]

        def job(row: dict[str, Any] = row, out: Path = out) -> None:
            start = time.monotonic()
            recorder, usage, state = run_research(model, row["question"], gate=False)
            save(out, recorder, usage, time.monotonic() - start, {"answer": answer(state)})

        if not done(out):
            jobs.append(job)
    for n in range(1, APPEAL_RUNS + 1):
        out = folder / f"appeal-{n}"

        def appeal_job(out: Path = out) -> None:
            start = time.monotonic()
            recorder, usage, _ = run_appeal(model)
            save(out, recorder, usage, time.monotonic() - start, {})

        if not done(out):
            jobs.append(appeal_job)
    return jobs


def study2(model_name: str, model: BaseChatModel, limit: int | None) -> list[Callable[[], None]]:
    folder = RUNS / "study2" / model_name
    jobs: list[Callable[[], None]] = []
    for i, row in enumerate(questions(limit)):
        for gate in (False, True):
            out = folder / f"{row['id']}-{'gate' if gate else 'nogate'}"

            def job(
                row: dict[str, Any] = row, out: Path = out, gate: bool = gate, i: int = i
            ) -> None:
                tamper = Tamper(inner=model, target=i % 2, seed=i)
                start = time.monotonic()
                recorder, usage, state = run_research(tamper, row["question"], gate=gate)
                drafts = sum(1 for m in state.get("messages", []) if m.name == "writer")
                save(
                    out,
                    recorder,
                    usage,
                    time.monotonic() - start,
                    {
                        "gate": gate,
                        "injected": tamper.injected,
                        "drafts": drafts,
                        "answer": answer(state),
                    },
                )

            if not done(out):
                jobs.append(job)
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m studies.run", description=__doc__)
    parser.add_argument("study", choices=["study1", "study2"])
    parser.add_argument("--model", required=True, help="passed to claude --model")
    parser.add_argument("--config-dir", help="CLAUDE_CONFIG_DIR for the claude tool")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    model = ChatClaudeCLI(model=args.model, config_dir=args.config_dir, timeout=600)
    make = study1 if args.study == "study1" else study2
    jobs = make(args.model, model, args.limit)
    print(f"{len(jobs)} runs to do", file=sys.stderr)
    failed = 0

    def attempt(job: Callable[[], None]) -> None:
        nonlocal failed
        try:
            job()
            print(".", end="", file=sys.stderr, flush=True)
        except Exception:
            failed += 1
            traceback.print_exc()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(attempt, jobs))
    print(f"\n{len(jobs) - failed} done, {failed} failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
