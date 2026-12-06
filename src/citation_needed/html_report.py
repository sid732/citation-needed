"""A single-file HTML report: the final answer with every sentence colored by its sources."""

from collections import defaultdict
from collections.abc import Sequence
from html import escape

from citation_needed.claims import Claim
from citation_needed.report import explain
from citation_needed.text import readable, sentences
from citation_needed.trace import Event, EventKind, Trace
from citation_needed.verdicts import ClaimCheck, Ref, Verdict, summarize

_RANK = {"ok": 0, "calc": 1, "warn": 2, "bad": 3}

_CSS = """
:root {
  --bg: #fbfaf7; --panel: #ffffff; --ink: #1d1d1b; --muted: #6b6860; --line: #e4e1d8;
  --ok: #1e7a46; --ok-bg: #e3f3e8; --calc: #2357a6; --calc-bg: #e4ecf8;
  --warn: #9a5b00; --warn-bg: #fbefd5; --bad: #b3261e; --bad-bg: #fbe3e0;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #161614; --panel: #1f1f1c; --ink: #ecebe6; --muted: #a29f95; --line: #34332e;
    --ok: #6fd39a; --ok-bg: #1d3326; --calc: #8fb6f2; --calc-bg: #1d2a40;
    --warn: #f0b85a; --warn-bg: #3a2c12; --bad: #f2867d; --bad-bg: #3e1f1c;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 880px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 1.5rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 0 0 4px; }
h3 { font-size: 1rem; margin: 0; }
.muted, .by { color: var(--muted); font-size: 0.9rem; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 8px; padding: 0; }
.chip { list-style: none; border-radius: 999px; padding: 2px 10px; font-size: 0.85rem;
  border: 1px solid var(--line); background: var(--panel); }
.legend { margin: 0 0 24px; padding: 0; display: grid; gap: 4px; font-size: 0.9rem; }
.legend li { list-style: none; display: flex; gap: 8px; align-items: baseline; }
.swatch { flex: none; width: 10px; height: 10px; border-radius: 2px; }
.swatch.ok { background: var(--ok); } .swatch.calc { background: var(--calc); }
.swatch.warn { background: var(--warn); } .swatch.bad { background: var(--bad); }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 12px;
  padding: 20px; margin: 0 0 20px; }
.text { white-space: pre-wrap; margin: 12px 0 16px; overflow-wrap: anywhere; }
.s { border-radius: 4px; padding: 1px 0; }
.s-ok { background: var(--ok-bg); }
.s-calc { background: var(--calc-bg); }
.s-warn { background: var(--warn-bg); }
.s-bad { background: var(--bad-bg); }
mark { background: none; color: inherit; font-weight: 600; text-decoration: underline 2px;
  text-underline-offset: 3px; }
mark.ok { text-decoration-color: var(--ok); }
mark.calc { text-decoration-color: var(--calc); }
mark.warn { text-decoration-color: var(--warn); }
mark.bad { text-decoration-color: var(--bad); }
mark a { color: inherit; text-decoration: none; }
sup.cn { color: var(--bad); font-size: 0.75rem; white-space: nowrap; }
.claims { margin: 0; padding: 0; border-top: 1px solid var(--line); }
.claims li { list-style: none; padding: 10px 0; border-bottom: 1px solid var(--line); }
.claims li:target, .source mark:target { outline: 2px solid var(--calc); outline-offset: 2px; }
.verdict { display: inline-block; min-width: 92px; font-size: 0.8rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.04em; }
.verdict.ok { color: var(--ok); } .verdict.calc { color: var(--calc); }
.verdict.warn { color: var(--warn); } .verdict.bad { color: var(--bad); }
.why { display: block; color: var(--muted); font-size: 0.9rem; }
blockquote { margin: 6px 0 0; padding: 4px 12px; border-left: 3px solid var(--line);
  color: var(--muted); font-size: 0.9rem; }
details { margin: 0 0 20px; }
summary { cursor: pointer; font-weight: 600; padding: 8px 0; }
.source { white-space: pre-wrap; font-size: 0.9rem; overflow-wrap: anywhere; margin: 8px 0 0; }
.source mark { text-decoration-color: var(--calc); }
a { color: var(--calc); }
"""

_SCRIPT = """
function openTarget() {
  const id = decodeURIComponent(location.hash.slice(1));
  const target = id && document.getElementById(id);
  if (!target) return;
  for (let d = target.closest("details"); d; d = d.parentElement.closest("details")) d.open = true;
  target.scrollIntoView({ block: "center" });
}
addEventListener("hashchange", openTarget);
openTarget();
"""

_LEGEND = [
    ("ok", "Green: the value is in a tool result or input, or was copied from a message that is."),
    (
        "calc",
        "Blue: arithmetic on sourced values, and recomputing it gives the same number.",
    ),
    ("warn", "Amber: a source hedged it (“likely”, “about”), and this message states it as fact."),
    ("bad", "Red: no source has it [citation needed], or the source says something different."),
]


def render_html(trace: Trace, checks: Sequence[ClaimCheck], *, title: str) -> str:
    by_event: dict[int, list[ClaimCheck]] = defaultdict(list)
    for check in checks:
        by_event[check.event.seq].append(check)
    targets = _targets(checks)
    messages = trace.messages
    sources = [e for e in trace if e.is_source]

    counts = summarize(checks)
    chips = "".join(
        f'<li class="chip"><span class="verdict {v.tone}">{counts.get(v, 0)} {v}</span></li>'
        for v in Verdict
    )
    legend = "".join(
        f'<li><span class="swatch {tone}"></span><span>{escape(text)}</span></li>'
        for tone, text in _LEGEND
    )
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(title)}</title><style>{_CSS}</style></head><body><main>",
        "<header><h1>citation-needed report</h1>",
        f'<p class="muted">{escape(title)}: {len(checks)} claims in {len(by_event)} agent '
        f"messages</p>",
        f'<ul class="chips">{chips}</ul><ul class="legend">{legend}</ul></header>',
    ]
    if messages:
        final = messages[-1]
        parts.append(_message(final, by_event[final.seq], "Final answer"))
        earlier = [m for m in messages[:-1] if by_event[m.seq]]
        if earlier:
            parts.append(f"<details><summary>Earlier agent messages ({len(earlier)})</summary>")
            parts.extend(_message(m, by_event[m.seq], m.label()) for m in earlier)
            parts.append("</details>")
    else:
        parts.append('<p class="muted">The trace has no agent messages.</p>')
    if sources:
        parts.append(f"<details><summary>Sources ({len(sources)})</summary>")
        parts.extend(_source(e, targets.get(e.seq, {})) for e in sources)
        parts.append("</details>")
    parts.append(f"</main><script>{_SCRIPT}</script></body></html>")
    return "\n".join(parts) + "\n"


def _targets(checks: Sequence[ClaimCheck]) -> dict[int, dict[int, Claim]]:
    """Claims in sources that some check points at, by event and start offset."""
    found: dict[int, dict[int, Claim]] = defaultdict(dict)
    for check in checks:
        for ref in (check.source, check.via, check.origin, *check.inputs):
            if ref is not None and ref.claim is not None:
                found[ref.event.seq][ref.claim.start] = ref.claim
    return found


def _message(event: Event, checks: list[ClaimCheck], heading: str) -> str:
    text = readable(event.text)
    step = f", step {event.step}" if event.step is not None else ""
    body = _colored(text, event.seq, checks)
    items = "".join(_claim_item(c) for c in checks)
    claims = f'<ol class="claims">{items}</ol>' if items else ""
    return (
        f'<section class="card" id="e{event.seq}"><h2>{escape(heading)}</h2>'
        f'<p class="by">{escape(event.label())}{step}</p>'
        f'<div class="text">{body}</div>{claims}</section>'
    )


def _colored(text: str, seq: int, checks: list[ClaimCheck]) -> str:
    out: list[str] = []
    pos = 0
    for start, end in sentences(text):
        inside = [c for c in checks if start <= c.claim.start < end]
        out.append(escape(text[pos:start]))
        if not inside:
            out.append(escape(text[start:end]))
        else:
            tone = max((c.verdict.tone for c in inside), key=_RANK.__getitem__)
            out.append(f'<span class="s s-{tone}">{_marked(text, start, end, seq, inside)}</span>')
        pos = end
    out.append(escape(text[pos:]))
    return "".join(out)


def _marked(text: str, start: int, end: int, seq: int, checks: list[ClaimCheck]) -> str:
    out: list[str] = []
    pos = start
    for check in sorted(checks, key=lambda c: c.claim.start):
        claim = check.claim
        if claim.start < pos:
            continue
        tone = check.verdict.tone
        out.append(escape(text[pos : claim.start]))
        label = escape(f"{check.verdict}: {explain(check)}", quote=True)
        out.append(
            f'<mark class="{tone}" id="e{seq}-{claim.start}" title="{label}">'
            f'<a href="#c{seq}-{claim.start}">{escape(claim.text)}</a></mark>'
        )
        if check.verdict is Verdict.FABRICATED:
            out.append('<sup class="cn">[citation needed]</sup>')
        pos = claim.end
    out.append(escape(text[pos:end]))
    return "".join(out)


def _claim_item(check: ClaimCheck) -> str:
    claim = check.claim
    tone = check.verdict.tone
    quotes = []
    seen: set[str] = set()
    for ref in (check.source, check.origin or check.via, *check.inputs):
        if ref is not None and _href(ref) not in seen:
            seen.add(_href(ref))
            quotes.append(
                f'<blockquote><a href="{_href(ref)}">{escape(ref.event.label())}</a>: '
                f"{escape(ref.excerpt)}</blockquote>"
            )
    return (
        f'<li id="c{check.event.seq}-{claim.start}"><span class="verdict {tone}">'
        f"{check.verdict}</span> <strong>{escape(claim.text)}</strong>"
        f'<span class="why">{escape(explain(check))}</span>{"".join(quotes)}</li>'
    )


def _href(ref: Ref) -> str:
    if ref.claim is not None:
        return f"#e{ref.event.seq}-{ref.claim.start}"
    return f"#e{ref.event.seq}"


def _source(event: Event, marks: dict[int, Claim]) -> str:
    text = readable(event.text)
    out: list[str] = []
    pos = 0
    for start in sorted(marks):
        claim = marks[start]
        if claim.start < pos:
            continue
        out.append(escape(text[pos : claim.start]))
        out.append(f'<mark id="e{event.seq}-{claim.start}">{escape(claim.text)}</mark>')
        pos = claim.end
    out.append(escape(text[pos:]))
    step = f", step {event.step}" if event.step is not None else ""
    node = f", in {event.node}" if event.node and event.kind is not EventKind.INPUT else ""
    return (
        f'<article class="card" id="e{event.seq}"><h3>{escape(event.label())}</h3>'
        f'<p class="by">{escape(str(event.kind))}{escape(node)}{step}</p>'
        f'<div class="source">{"".join(out)}</div></article>'
    )
