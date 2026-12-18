"""Turn the saved runs and labels into the numbers in RESULTS.md.

    uv run python -m studies.analyze

Reads runs/ and labels/, and writes results.json and RESULTS.md. No model calls: every
number here comes from the saved traces, so anyone can recompute it.
"""

import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from citation_needed import ClaimCheck, Trace, Verdict, check_trace
from citation_needed.claims import extract_claims

from .label import DEV, LABEL_FOR, TEST, claim_id, population, run_id
from .label import RUNS as STUDY1

HERE = Path(__file__).parent
RUNS = HERE / "runs"
VERDICTS = [str(v) for v in Verdict]


def final_checks(checks: list[ClaimCheck]) -> list[ClaimCheck]:
    """The checks on the last writer message, the run's final answer."""
    drafts = [c.event.seq for c in checks if c.event.node == "writer"]
    if not drafts:
        return []
    last = max(drafts)
    return [c for c in checks if c.event.seq == last]


def study1() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for folder in sorted((RUNS / "study1").glob("*")):
        for target in ("research", "appeal"):
            paths = sorted(
                p
                for p in folder.glob("*.jsonl.gz")
                if p.name.startswith("appeal") == (target == "appeal")
            )
            if not paths:
                continue
            final: Counter[str] = Counter()
            notes: Counter[str] = Counter()
            runs_with_problem = 0
            seconds = 0.0
            for path in paths:
                trace = Trace.read(path)
                start = time.perf_counter()
                checks = check_trace(trace)
                seconds += time.perf_counter() - start
                last = final_checks(checks)
                final.update(str(c.verdict) for c in last)
                notes.update(str(c.verdict) for c in checks if c.event.node != "writer")
                if any(c.verdict in (Verdict.FABRICATED, Verdict.MUTATED) for c in last):
                    runs_with_problem += 1
            meta = [json.loads(p.with_name(run_id(p) + ".json").read_text()) for p in paths]
            out[f"{folder.name}/{target}"] = {
                "runs": len(paths),
                "final_answer": _shares(final),
                "intermediate": _shares(notes),
                "runs_with_fabricated_or_mutated_final_claim": runs_with_problem,
                "check_ms_per_run": round(1000 * seconds / len(paths), 1),
                "model_calls_per_run": round(sum(m["calls"] for m in meta) / len(meta), 1),
            }
    return out


def _shares(counts: Counter[str]) -> dict[str, Any]:
    total = sum(counts.values())
    return {
        "claims": total,
        "counts": {v: counts.get(v, 0) for v in VERDICTS},
        "percent": {v: round(100 * counts.get(v, 0) / total, 1) if total else 0 for v in VERDICTS},
    }


def _numbers(text: str) -> set[Decimal]:
    return {c.number for c in extract_claims(text) if c.number is not None}


def study2() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for folder in sorted((RUNS / "study2").glob("*")):
        rows: dict[bool, list[dict[str, Any]]] = defaultdict(list)
        for path in sorted(folder.glob("*.jsonl.gz")):
            meta = json.loads(path.with_name(run_id(path) + ".json").read_text())
            injected = meta.get("injected")
            if not injected:
                continue
            trace = Trace.read(path)
            checks = check_trace(trace)
            tampered = [
                c
                for c in checks
                if c.event.node == "researcher"
                and c.claim.start == injected["start"]
                and c.claim.text == injected["injected"]
            ]
            number = Decimal(injected["number"])
            rows[meta["gate"]].append(
                {
                    "question": run_id(path).rsplit("-", 1)[0],
                    "detected": bool(tampered) and not tampered[0].verdict.ok,
                    "verdict": str(tampered[0].verdict) if tampered else None,
                    "in_first_draft": number in _numbers(_first_draft(trace)),
                    "in_final_answer": number in _numbers(meta["answer"]),
                    "drafts": meta["drafts"],
                    "seconds": meta["seconds"],
                    "calls": meta["calls"],
                    "tokens": meta["input_tokens"] + meta["output_tokens"],
                }
            )
        result: dict[str, Any] = {}
        for gate, items in sorted(rows.items()):
            n = len(items)
            result["gate_on" if gate else "gate_off"] = {
                "runs": n,
                "detector_recall": _rate(sum(r["detected"] for r in items), n),
                "verdicts": dict(Counter(r["verdict"] for r in items)),
                "reached_first_draft": _rate(sum(r["in_first_draft"] for r in items), n),
                "reached_final_answer": _rate(sum(r["in_final_answer"] for r in items), n),
                "mean_retries": round(sum(r["drafts"] - 1 for r in items) / n, 2) if n else 0,
                "mean_seconds": round(sum(r["seconds"] for r in items) / n, 1) if n else 0,
                "mean_calls": round(sum(r["calls"] for r in items) / n, 1) if n else 0,
                "mean_tokens": round(sum(r["tokens"] for r in items) / n) if n else 0,
            }
        out[folder.name] = result
    return out


def _first_draft(trace: Trace) -> str:
    drafts = [e.text for e in trace.messages if e.node == "writer"]
    return drafts[0] if drafts else ""


def _rate(hits: int, n: int) -> dict[str, Any]:
    return {"count": hits, "of": n, "percent": round(100 * hits / n, 1) if n else 0}


FLAGS = frozenset({"fabricated", "mutated", "laundered"})
PROBLEMS = frozenset({"unsupported", "changed", "hedge_dropped"})


def correct(verdict: str, label: str) -> bool:
    """True if the label agrees with the verdict. A relayed claim was copied from an earlier
    claim that checks out, so a relayed value that the label calls computed is right too.
    """
    return LABEL_FOR[Verdict(verdict)] == label or (verdict == "relayed" and label == "computed")


def recheck(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The labeled claims with the verdict the detector gives them now. A claim the detector
    no longer extracts (a label like "4A" that it now skips) is left out.
    """
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_run[row["run"]].append(row)
    out = []
    for run, items in by_run.items():
        checks = {claim_id(c): c for c in check_trace(Trace.read(STUDY1 / f"{run}.jsonl.gz"))}
        for row in items:
            if check := checks.get(row["id"]):
                out.append({**row, "verdict": str(check.verdict)})
    return out


def accuracy(rows: list[dict[str, Any]], sizes: dict[str, int] | None) -> dict[str, Any]:
    """Precision per verdict and, given the population sizes the sample was drawn from,
    recall per label weighted back to the population.
    """
    sampled = Counter(r["verdict"] for r in rows)
    weight = {v: (sizes.get(v, 0) / n if sizes else 1.0) for v, n in sampled.items()}
    by_verdict = {}
    for verdict in VERDICTS:
        mine = [r for r in rows if r["verdict"] == verdict]
        right = sum(correct(verdict, r["label"]) for r in mine)
        by_verdict[verdict] = {"sampled": len(mine), "precision": _rate(right, len(mine))}

    def share(items: list[dict[str, Any]], test: Callable[[dict[str, Any]], bool]) -> float | None:
        total = sum(weight[r["verdict"]] for r in items)
        hit = sum(weight[r["verdict"]] for r in items if test(r))
        return round(100 * hit / total, 1) if total else None

    flagged = [r for r in rows if r["verdict"] in FLAGS]
    passed = [r for r in rows if r["verdict"] not in FLAGS]
    problems = [r for r in rows if r["label"] in PROBLEMS]
    out: dict[str, Any] = {
        "labeled": len(rows),
        "by_verdict": by_verdict,
        "flagged_are_problems": share(flagged, lambda r: r["label"] in PROBLEMS),
        "passed_check_out": share(passed, lambda r: r["label"] not in PROBLEMS),
    }
    if sizes:
        out["problems_flagged"] = share(problems, lambda r: r["verdict"] in FLAGS)
        out["by_label"] = {}
        for label in dict.fromkeys(LABEL_FOR.values()):
            mine = [r for r in rows if r["label"] == label]
            out["by_label"][label] = {
                "labeled": len(mine),
                "weighted_recall": share(mine, lambda r: correct(r["verdict"], r["label"])),
            }
        out["confusion"] = {
            v: dict(Counter(r["label"] for r in rows if r["verdict"] == v)) for v in VERDICTS
        }
    return out


def _same(rows: list[dict[str, Any]], now: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows whose verdict is the same now as when they were sampled."""
    was = {(r["run"], r["id"]): r["verdict"] for r in rows}
    return [r for r in now if was[(r["run"], r["id"])] == r["verdict"]]


def detector() -> dict[str, Any]:
    out: dict[str, Any] = {}
    sizes = {v: len(items) for v, items in population().items()}
    for path in sorted(TEST.glob("*.jsonl")):
        rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["label"]]
        out[f"test/{path.stem}"] = {
            "population": sizes,
            **accuracy(rows, sizes),
            "changed_since_sampling": len(rows) - len(_same(rows, recheck(rows))),
        }
    for path in sorted(DEV.glob("*.jsonl")):
        rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["label"]]
        now = recheck(rows)
        out[f"dev/{path.stem}"] = {
            "before_fixes": accuracy(rows, None),
            "after_fixes": accuracy(now, None),
            "no_longer_claims": len(rows) - len(now),
        }
    return out


def main() -> int:
    results = {"study1": study1(), "study2": study2(), "detector": detector()}
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (HERE / "RESULTS.md").write_text(render(results))
    print(render(results))
    return 0


def table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def pct(value: Any) -> str:
    return f"{value}%"


def render(results: dict[str, Any]) -> str:
    lines = ["# Results", "", "Made by `uv run python -m studies.analyze` from the saved runs.", ""]
    lines += ["## Study 1: how often claims break", ""]
    lines += ["Share of claims in each run's final answer, by verdict. Gate off.", ""]
    rows = []
    for name, row in results["study1"].items():
        final = row["final_answer"]
        bad = row["runs_with_fabricated_or_mutated_final_claim"]
        shares = [pct(final["percent"][v]) for v in VERDICTS]
        rows.append([name, row["runs"], final["claims"], *shares, f"{bad} of {row['runs']}"])
    header = ["Model / target", "Runs", "Claims", *VERDICTS, "Runs with a bad final claim"]
    lines += table(header, rows)
    ms = [row["check_ms_per_run"] for row in results["study1"].values()]
    calls = [row["model_calls_per_run"] for row in results["study1"].values()]
    if ms:
        lines += [
            "",
            f"Checking a run took {min(ms):.0f} to {max(ms):.0f} ms, with no model calls. "
            f"The runs themselves made {min(calls):.1f} to {max(calls):.1f} model calls each.",
        ]
    lines += ["", "Agent notes before the final answer:", ""]
    rows = []
    for name, row in results["study1"].items():
        notes = row["intermediate"]
        rows.append([name, notes["claims"], *[pct(notes["percent"][v]) for v in VERDICTS]])
    lines += table(["Model / target", "Claims", *VERDICTS], rows)

    lines += ["", "## Study 2: injected errors", ""]
    lines += ["One number a researcher copied from its search results is changed in its notes.", ""]
    rows = []
    for model, by_gate in results["study2"].items():
        for gate, row in by_gate.items():
            rows.append(
                [
                    model,
                    gate.replace("_", " "),
                    row["runs"],
                    pct(row["detector_recall"]["percent"]),
                    pct(row["reached_first_draft"]["percent"]),
                    pct(row["reached_final_answer"]["percent"]),
                    row["mean_retries"],
                    row["mean_seconds"],
                    row["mean_calls"],
                    f"{row['mean_tokens']:,}",
                ]
            )
    header = [
        "Model",
        "Gate",
        "Runs",
        "Detector recall",
        "In first draft",
        "In final answer",
        "Retries",
        "Seconds",
        "Model calls",
        "Tokens",
    ]
    lines += table(header, rows)

    lines += ["", "## Detector accuracy against reference labels", ""]
    lines += [
        "A model labeled each sampled claim against the run's sources. It saw the claim, the "
        "sentence it is in and the sources, but not the tool's verdict. These are model labels, "
        "not human ones.",
        "",
    ]
    for name, row in results["detector"].items():
        kind, labeler = name.split("/", 1)
        if kind == "test":
            total = sum(row["population"].values())
            lines += [
                f"### Test sample ({labeler})",
                "",
                f"{row['labeled']} claims from the Study 1 agent messages, a fixed number per "
                "verdict, none of them in the dev sample. Shares are weighted back to all "
                f"{total:,} claims in those messages.",
                "",
                f"- Flagged claims (fabricated, mutated or laundered) that the labels call a "
                f"problem: {pct(row['flagged_are_problems'])}",
                f"- Problem claims that the tool flags: {pct(row['problems_flagged'])}",
                f"- Passed claims that the labels say check out: {pct(row['passed_check_out'])}",
                "",
            ]
            rows = []
            for verdict, item in row["by_verdict"].items():
                p = item["precision"]
                share = f"{p['percent']}% ({p['count']} of {p['of']})" if p["of"] else "n/a"
                rows.append([verdict, item["sampled"], share])
            lines += table(["Tool verdict", "Sampled", "Precision"], rows)
            lines.append("")
            rows = []
            for label, item in row["by_label"].items():
                value = "n/a" if item["weighted_recall"] is None else pct(item["weighted_recall"])
                rows.append([label, item["labeled"], value])
            lines += table(["Reference label", "Labeled", "Recall, weighted"], rows)
            lines.append("")
        else:
            before, after = row["before_fixes"], row["after_fixes"]
            lines += [
                f"### Dev sample ({labeler})",
                "",
                f"{before['labeled']} claims, labeled the same way, were used to find and fix "
                "mistakes in the detector before the test sample was drawn, so they are not a "
                "fair measure of it. Unweighted, flagged claims that the labels call a problem "
                f"went from {pct(before['flagged_are_problems'])} before the fixes to "
                f"{pct(after['flagged_are_problems'])} after them. {row['no_longer_claims']} of "
                'the claims are no longer extracted at all, mostly labels like "4A" read as '
                "numbers.",
                "",
            ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
