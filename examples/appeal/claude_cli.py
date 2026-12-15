"""A LangChain chat model that runs the `claude` command-line tool in print mode."""

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ClaudeCLIError(RuntimeError):
    pass


class ChatClaudeCLI(BaseChatModel):
    """Chat model backed by `claude -p`, using the login of the local Claude Code install.

    The tool runs with no built-in tools, no MCP servers, no settings files and no saved
    session, from an empty temporary directory, so only the prompt reaches the model.
    Bind json_schema to get structured output:

        model.bind(json_schema=Route.model_json_schema()).invoke(messages)

    The reply's content is then the JSON object as text.
    """

    model: str | None = None
    command: str = "claude"
    config_dir: str | None = None
    timeout: float = 300.0

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        schema = kwargs.get("json_schema")
        system, prompt = _split(messages)
        args = [
            self.command,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
        ]
        if system:
            args += ["--system-prompt", system]
        if self.model:
            args += ["--model", self.model]
        if schema is not None:
            args += ["--json-schema", json.dumps(schema)]
        env = dict(os.environ)
        if self.config_dir:
            env["CLAUDE_CONFIG_DIR"] = self.config_dir
        with tempfile.TemporaryDirectory() as cwd:
            done = subprocess.run(
                args,
                input=prompt,
                capture_output=True,
                text=True,
                cwd=cwd,
                env=env,
                timeout=self.timeout,
                check=False,
            )
        try:
            reply = json.loads(done.stdout)
        except json.JSONDecodeError:
            detail = (done.stderr or done.stdout).strip()[:500]
            raise ClaudeCLIError(f"claude exited with {done.returncode}: {detail}") from None
        if reply.get("is_error"):
            raise ClaudeCLIError(str(reply.get("result", "claude reported an error")))
        if schema is not None and "structured_output" in reply:
            content = json.dumps(reply["structured_output"])
        else:
            content = str(reply.get("result", ""))
        usage = reply.get("usage") or {}
        sent = sum(
            int(usage.get(key) or 0)
            for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        received = int(usage.get("output_tokens") or 0)
        message = AIMessage(
            content,
            usage_metadata={
                "input_tokens": sent,
                "output_tokens": received,
                "total_tokens": sent + received,
            },
            response_metadata={"duration_ms": reply.get("duration_ms"), "model": self.model},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def _split(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """The system prompt, and the rest of the conversation as one prompt."""
    system = "\n\n".join(m.text for m in messages if isinstance(m, SystemMessage))
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    if len(rest) == 1:
        return system, rest[0].text
    turns = [f"[{'assistant' if isinstance(m, AIMessage) else 'user'}]\n{m.text}" for m in rest]
    return system, "\n\n".join(turns)
