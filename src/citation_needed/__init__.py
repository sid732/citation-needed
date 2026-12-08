"""Trace claims in multi-agent runs back to the tool results they came from."""

from citation_needed.capture import TraceRecorder
from citation_needed.checkpoints import trace_from_history, trace_from_messages
from citation_needed.claims import Claim, DateValue, Kind, Vocabulary, extract_claims
from citation_needed.gate import citation_gate
from citation_needed.html_report import render_html
from citation_needed.judge import Judge, ModelJudge
from citation_needed.trace import Event, EventKind, Trace, TraceFormatError
from citation_needed.verdicts import ClaimCheck, Ref, Verdict, check_trace, summarize

__all__ = [
    "Claim",
    "ClaimCheck",
    "DateValue",
    "Event",
    "EventKind",
    "Judge",
    "Kind",
    "ModelJudge",
    "Ref",
    "Trace",
    "TraceFormatError",
    "TraceRecorder",
    "Verdict",
    "Vocabulary",
    "check_trace",
    "citation_gate",
    "extract_claims",
    "render_html",
    "summarize",
    "trace_from_history",
    "trace_from_messages",
]
