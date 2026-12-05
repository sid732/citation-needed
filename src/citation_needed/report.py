"""Print the verdicts as a terminal report or as JSON."""

import json
from collections.abc import Sequence
from itertools import groupby
from typing import Any

from citation_needed.verdicts import ClaimCheck, Ref, Verdict, summarize

_COLORS = {"ok": "32", "calc": "33", "warn": "33", "bad": "31"}
_INDENT = " " * 14


def explain(check: ClaimCheck) -> str:
    source, via, origin = check.source, check.via, check.origin
    verdict = check.verdict
    if verdict is Verdict.GROUNDED and source:
        how = " (model check)" if check.by_model else ""
        return f"from {source.event.label()}{how}"
    if verdict is Verdict.RELAYED and via:
        where = f", which has it from {source.event.label()}" if source else ""
        return f"copied from {via.event.label()}{where}"
    if verdict is Verdict.COMPUTED:
        places = ", ".join(dict.fromkeys(ref.event.label() for ref in check.inputs))
        return f"= {check.note}, from {places}"
    if verdict is Verdict.LAUNDERED and source:
        said = f'{_said(source)} with "{check.note}"'
        if origin:
            return f"hedge dropped in {origin.event.label()}: {said}"
        return f"{said}, stated here as fact"
    if verdict is Verdict.MUTATED and source:
        said = _said(source)
        if origin:
            return f"changed in {origin.event.label()}: {said} ({check.note})"
        return f"{said} ({check.note})"
    if origin:
        return f"[citation needed], first appeared in {origin.event.label()}"
    return "[citation needed]"


def render_text(
    checks: Sequence[ClaimCheck],
    *,
    title: str,
    show_all: bool = False,
    color: bool = False,
) -> str:
    shown = [c for c in checks if show_all or not c.verdict.ok]
    lines = [title, ""]
    for event, group in groupby(shown, key=lambda c: c.event):
        step = f" (step {event.step})" if event.step is not None else ""
        lines.append(f"{event.label()}{step}")
        for check in group:
            verdict = f"{check.verdict:<12}"
            if color:
                verdict = f"\033[{_COLORS[check.verdict.tone]}m{verdict}\033[0m"
            lines.append(f"  {verdict}{check.claim.text}")
            lines.append(f"{_INDENT}{explain(check)}")
            if not check.verdict.ok and check.claim.snippet != check.claim.text:
                lines.append(f"{_INDENT}in: {check.claim.snippet}")
        lines.append("")
    if not shown:
        lines.append("every claim traces to a source" if checks else "no checkable claims")
        lines.append("")
    lines.append(_summary_line(checks))
    return "\n".join(lines) + "\n"


def render_json(checks: Sequence[ClaimCheck], *, title: str) -> str:
    counts = summarize(checks)
    data = {
        "trace": title,
        "summary": {str(v): counts.get(v, 0) for v in Verdict},
        "claims": [_check_dict(c) for c in checks],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _summary_line(checks: Sequence[ClaimCheck]) -> str:
    counts = summarize(checks)
    messages = len({c.event.seq for c in checks})
    parts = ", ".join(f"{counts.get(v, 0)} {v}" for v in Verdict)
    claims = "claim" if len(checks) == 1 else "claims"
    where = "message" if messages == 1 else "messages"
    line = f"{len(checks)} {claims} in {messages} agent {where}: {parts}"
    by_model = sum(c.by_model for c in checks)
    if by_model:
        line += f" ({by_model} found by the model check)"
    return line


def _said(ref: Ref) -> str:
    what = ref.claim.text if ref.claim else ref.excerpt
    return f'{ref.event.label()} says "{what}"'


def _check_dict(check: ClaimCheck) -> dict[str, Any]:
    return {
        "event": check.event.seq,
        "node": check.event.node,
        "kind": str(check.claim.kind),
        "text": check.claim.text,
        "value": str(check.claim.value),
        "verdict": str(check.verdict),
        "note": check.note or None,
        "by_model": check.by_model,
        "explanation": explain(check),
        "snippet": check.claim.snippet,
        "source": _ref_dict(check.source),
        "via": _ref_dict(check.via),
        "origin": _ref_dict(check.origin),
        "inputs": [_ref_dict(ref) for ref in check.inputs],
    }


def _ref_dict(ref: Ref | None) -> dict[str, Any] | None:
    if ref is None:
        return None
    return {
        "event": ref.event.seq,
        "kind": str(ref.event.kind),
        "node": ref.event.node,
        "name": ref.event.name,
        "text": ref.claim.text if ref.claim else None,
        "excerpt": ref.excerpt,
    }
