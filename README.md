# citation-needed

Trace every claim in a LangGraph multi-agent run back to the tool result it came from, and flag the claims that have none.

In a multi-agent run, one agent's guess can become the next agent's fact. citation-needed follows each number, date, code and name through the handoffs and reports where it first appeared. A claim that no tool result supports gets `[citation needed]`.

**Status:** early development, not on PyPI yet. Recording a run and checking it from the command line work. The gate, the HTML report and the measured results are still to come. [docs/design.md](docs/design.md) describes what v0.1 will do and how it will be measured.

## Usage

Record a run with the callback handler:

```python
from citation_needed import TraceRecorder

recorder = TraceRecorder()
graph.invoke(inputs, {"callbacks": [recorder]})
recorder.trace.write("run.jsonl")
```

Then check it:

```console
$ citation-needed check run.jsonl
run.jsonl

researcher [2] (step 1)
  mutated     31%
              tool web_search [1] says "13%" (digits swapped)
              in: Revenue grew 31% year over year.
  fabricated  40%
              [citation needed]
              in: It likely leads the market with 40% share.

writer/draft [3] (step 1)
  mutated     Dana Whitfeld
              researcher [2] says "Dana Whitfield" (spelled differently)
  ...

14 claims in 2 agent messages: 8 grounded, 0 relayed, 3 mutated, 3 fabricated
```

`--all` also lists the claims that check out, `--final` limits the report to the last agent message, and `--json` prints JSON. The exit code is 1 when any claim gets a verdict listed in `--fail-on` (default `fabricated,mutated`).

For a graph with a checkpointer that keeps messages in state, `trace_from_history(graph, config)` builds the same trace after the run.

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
