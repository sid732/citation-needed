# citation-needed

Trace every claim in a LangGraph multi-agent run back to the tool result it came from, and flag the claims that have none.

In a multi-agent run, one agent's guess can become the next agent's fact. citation-needed follows each number, date, code and name through the handoffs and reports where it first appeared. A claim that no tool result supports gets `[citation needed]`.

**Status:** early development, not on PyPI yet. Recording a run, checking it, the HTML report and the gate work. The measured results are still to come. [docs/design.md](docs/design.md) describes what v0.1 will do and how it will be measured.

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

14 claims in 2 agent messages: 8 grounded, 0 relayed, 0 computed, 0 laundered, 3 mutated, 3 fabricated
```

`--all` also lists the claims that check out, `--final` limits the report to the last agent message, `--json` prints JSON, and `--html report.html` writes the HTML report. The exit code is 1 when any claim gets a verdict listed in `--fail-on` (default `fabricated,mutated,laundered`).

For a graph with a checkpointer that keeps messages in state, `trace_from_history(graph, config)` builds the same trace after the run.

### Verdicts

| Verdict | Meaning |
|---|---|
| grounded | A tool result or input before this message has the value. |
| relayed | Copied from an earlier agent message whose claim checks out. |
| computed | Arithmetic on sourced values (sum, difference, share, percent change), and recomputing it gives the same number. |
| laundered | The source hedged it ("likely", "about"), and this message states it as fact. |
| mutated | The nearest source has a different value: swapped digits, a shifted date, a misspelled name. |
| fabricated | No source at all. Reported as `[citation needed]`. |

### Gate

`citation_gate` is a node to put after an agent. When the agent's latest message has a fabricated, mutated or laundered claim, it sends the agent back with a list of those claims and what the sources say. After two tries it calls `interrupt()`, and a person resumes the graph with `"approve"`, `"drop"` (removes the sentences with those claims) or `{"edit": text}`.

```python
from citation_needed import citation_gate

graph.add_node("writer", writer)
graph.add_node("gate", citation_gate("writer", next=END))
graph.add_edge("writer", "gate")
```

The gate reads the run from the `TraceRecorder` in the graph's callbacks. Without one, it reads the messages in state. The state needs an int field `citation_retries`.

### Model check

Some claims are sourced in other words ("half" for 50%). Pass a judge to also ask a model about claims that would otherwise be fabricated:

```python
from citation_needed import ModelJudge, check_trace

checks = check_trace(trace, judge=ModelJudge(chat_model))
```

The model sees the five source sentences that share the most words with the claim and names the one that supports it, if any. At most 20 claims per trace go to the model, and the report marks the ones it settled.

## Demo

[examples/appeal](examples/appeal) is a LangGraph graph that writes an appeal for a denied insurance claim, using a synthetic patient record and a public coverage policy, with the gate in front of the letter.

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
