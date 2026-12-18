"""Reference labels for the detector: a sample of Study 1 claims, labeled by a model.

    uv run python -m studies.label --model claude-opus-5-5

Claims are sampled from the agent messages of the Study 1 runs, a fixed number per
verdict so the rare verdicts get enough examples. The labeling model sees each claim, the
sentence it is in, and the run's sources, but not the tool's verdict. Labels are written to
labels/test/<model>.jsonl, one line per claim, and runs already labeled are skipped.

labels/dev/ holds an earlier sample, labeled the same way, that was used to find and fix
mistakes in the detector. The test sample leaves out every claim in it, so the reported
accuracy comes from claims the fixes were not made on.

These are model labels, not human ones.
"""

import argparse
import json
import random
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from citation_needed import ClaimCheck, Trace, Verdict, check_trace
from examples.appeal.claude_cli import ChatClaudeCLI
from examples.appeal.graph import ask

HERE = Path(__file__).parent
RUNS = HERE / "runs" / "study1"
LABELS = HERE / "labels"
DEV = LABELS / "dev"
TEST = LABELS / "test"
QUOTA = {
    Verdict.GROUNDED: 90,
    Verdict.RELAYED: 45,
    Verdict.COMPUTED: 30,
    Verdict.LAUNDERED: 30,
    Verdict.MUTATED: 50,
    Verdict.FABRICATED: 55,
}
LABEL_FOR = {
    Verdict.GROUNDED: "supported",
    Verdict.RELAYED: "supported",
    Verdict.COMPUTED: "computed",
    Verdict.LAUNDERED: "hedge_dropped",
    Verdict.MUTATED: "changed",
    Verdict.FABRICATED: "unsupported",
}
Label = Literal["supported", "computed", "hedge_dropped", "changed", "unsupported"]

INSTRUCTIONS = """You check claims in the messages of a multi-agent run against the run's
sources. Each claim is a value (a number, date, amount, code, name or quote) in a sentence
of an agent message. Label each one:
- supported: a source listed before the message states this value for this fact. Rounding
  that keeps the meaning, a different unit for the same amount, or a different but
  equivalent wording counts as supported.
- computed: no source states it, but simple arithmetic on values the sources give
  produces it (a sum, a difference, a share, a percent change, days between two dates).
- hedge_dropped: a source states it with a hedge ("about", "likely", "estimated", "may"),
  and the sentence states it as plain fact.
- changed: a source gives a different value for the same fact.
- unsupported: no source gives it, and it cannot be computed from them.
Only sources with a number lower than the message's number count. Judge the value in its
sentence: the fact it is attached to must match, not just the number. Answer for every
claim id."""


class Labeled(BaseModel):
    id: str
    label: Label
    reason: str


class Labels(BaseModel):
    labels: list[Labeled]


def run_id(path: Path) -> str:
    """The run's name: its trace file name without .jsonl.gz."""
    return path.name.removesuffix(".jsonl.gz")


def population() -> dict[str, list[tuple[str, ClaimCheck]]]:
    """Every claim in every Study 1 agent message, by verdict, with its run's name."""
    found: dict[str, list[tuple[str, ClaimCheck]]] = defaultdict(list)
    for path in sorted(RUNS.glob("*/*.jsonl.gz")):
        run = f"{path.parent.name}/{run_id(path)}"
        for check in check_trace(Trace.read(path)):
            found[str(check.verdict)].append((run, check))
    return found


def dev_claims() -> set[tuple[str, str]]:
    """(run, claim id) of every claim in the dev labels."""
    return {
        (row["run"], row["id"])
        for path in DEV.glob("*.jsonl")
        for row in map(json.loads, path.read_text().splitlines())
    }


def sample(seed: int = 1) -> dict[str, list[tuple[str, ClaimCheck]]]:
    """The claims to label, grouped by run."""
    rng = random.Random(seed)
    by_run: dict[str, list[tuple[str, ClaimCheck]]] = defaultdict(list)
    found = population()
    skip = dev_claims()
    for verdict, quota in QUOTA.items():
        candidates = found.get(str(verdict), [])
        pool = [(run, c) for run, c in candidates if (run, claim_id(c)) not in skip]
        for run, check in rng.sample(pool, min(quota, len(pool))):
            by_run[run].append((run, check))
    return by_run


def claim_id(check: ClaimCheck) -> str:
    return f"{check.event.seq}:{check.claim.start}"


def prompt(trace: Trace, checks: list[ClaimCheck]) -> str:
    last = max(c.event.seq for c in checks)
    sources = [f"[{e.seq}] {e.label()}:\n{e.text}" for e in trace if e.is_source and e.seq < last]
    claims = [
        f'- id {claim_id(c)}, message [{c.event.seq}]: "{c.claim.text}" in: {c.claim.snippet}'
        for c in checks
    ]
    return "Sources:\n\n" + "\n\n".join(sources) + "\n\nClaims to label:\n" + "\n".join(claims)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m studies.label", description=__doc__)
    parser.add_argument("--model", required=True, help="passed to claude --model")
    parser.add_argument("--config-dir", help="CLAUDE_CONFIG_DIR for the claude tool")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)

    model = ChatClaudeCLI(model=args.model, config_dir=args.config_dir, timeout=900)
    out = TEST / f"{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["run"] for line in out.read_text().splitlines()}
    todo = {run: items for run, items in sample().items() if run not in done}
    print(f"{sum(len(v) for v in todo.values())} claims in {len(todo)} runs", file=sys.stderr)

    def label(run: str, items: list[tuple[str, ClaimCheck]]) -> list[dict[str, Any]]:
        trace = Trace.read(RUNS / f"{run}.jsonl.gz")
        checks = [c for _, c in items]
        messages = [SystemMessage(INSTRUCTIONS), HumanMessage(prompt(trace, checks))]
        answer = ask(model, Labels, messages)
        given = {item.id: item for item in answer.labels}
        rows = []
        for check in checks:
            item = given.get(claim_id(check))
            rows.append(
                {
                    "run": run,
                    "id": claim_id(check),
                    "claim": check.claim.text,
                    "verdict": str(check.verdict),
                    "label": item.label if item else None,
                    "reason": item.reason if item else "",
                }
            )
        return rows

    def attempt(job: tuple[str, list[tuple[str, ClaimCheck]]]) -> list[dict[str, Any]]:
        try:
            return label(*job)
        except Exception:
            traceback.print_exc()
            return []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(attempt, todo.items()):
            with out.open("a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(".", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
