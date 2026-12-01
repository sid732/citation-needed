# citation-needed

Trace every claim in a LangGraph multi-agent run back to the tool result it came from, and flag the claims that have none.

In a multi-agent run, one agent's guess can become the next agent's fact. citation-needed follows each number, date, code and name through the handoffs and reports where it first appeared. A claim that no tool result supports gets `[citation needed]`.

**Status:** early development. Nothing is usable yet. [docs/design.md](docs/design.md) describes what v0.1 will do and how it will be measured.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and pull request flow.

## License

[MIT](LICENSE)
