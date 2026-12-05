"""The optional model check, for claims a source states in other words ("half" for 50%)."""

import json
import re
from collections.abc import Sequence
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from citation_needed.capture import to_text
from citation_needed.claims import Claim

_SYSTEM = """\
You check one claim from an AI agent's answer against numbered passages from its sources.

A passage supports the claim only if it states the same fact, possibly in other words or \
other units ("half" supports "50%", "two weeks" supports "14 days"). Close is not enough: \
a different number, date, name or code does not support the claim. Do not use outside \
knowledge.

Reply with JSON only: {"passage": N} for the number of the supporting passage, or \
{"passage": null} if none of them supports it."""

_JSON = re.compile(r"\{.*?\}", re.DOTALL)


class Judge(Protocol):
    def __call__(self, claim: Claim, passages: Sequence[str]) -> int | None:
        """The index of the passage that supports the claim, or None."""
        ...


class ModelJudge:
    """Asks a LangChain chat model whether any passage supports a claim."""

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    def __call__(self, claim: Claim, passages: Sequence[str]) -> int | None:
        numbered = "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
        prompt = f"Claim: {claim.text}\nIn the sentence: {claim.snippet}\n\nPassages:\n{numbered}"
        reply = self.model.invoke([SystemMessage(_SYSTEM), HumanMessage(prompt)])
        return parse_reply(to_text(reply.content), len(passages))


def parse_reply(text: str, count: int) -> int | None:
    """Read {"passage": N} out of a reply, as a 0-based index. Anything else means no."""
    for match in _JSON.finditer(text):
        try:
            data = json.loads(match.group())
        except ValueError:
            continue
        number = data.get("passage") if isinstance(data, dict) else None
        if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= count:
            return number - 1
        return None
    return None
