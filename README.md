# citation-needed

[![PyPI](https://img.shields.io/pypi/v/citation-needed)](https://pypi.org/project/citation-needed/)
[![CI](https://github.com/sid732/citation-needed/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sid732/citation-needed/actions/workflows/ci.yml)

Trace every claim in a LangGraph multi-agent run back to the tool result it came from, and flag the claims that have none.

In a multi-agent run, one agent's guess can become the next agent's fact. citation-needed follows each number, date, code and name through the handoffs and reports where it first appeared. A claim that no tool result supports gets `[citation needed]`.

**Status:** version 0.1.0, on [PyPI](https://pypi.org/project/citation-needed/). The numbers under [Results](#results) come from real runs. [docs/design.md](https://github.com/sid732/citation-needed/blob/main/docs/design.md) describes the design and how it was measured.

## Install

```sh
pip install citation-needed
```

It needs Python 3.11 or later. If you only want the `citation-needed` command, `uv tool install citation-needed` or `pipx install citation-needed` puts it in an environment of its own.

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

## Results

Measured on December 18, 2026, on two LangGraph graphs with Claude Haiku 5.5 and Claude Sonnet 5.5 as the agents: a research graph (a lead agent, researcher subagents and a writer) answering 50 questions from a closed corpus of 318 public health pages, and the appeal demo below. The method and every table are in [studies/README.md](https://github.com/sid732/citation-needed/blob/main/studies/README.md) and [studies/RESULTS.md](https://github.com/sid732/citation-needed/blob/main/studies/RESULTS.md).

**How often claims break.** In the research graph's final answers, 2.6% of claims were flagged on both models (out of 1,151 claims from Haiku and 1,451 from Sonnet), and 15 of 50 answers from each model had a fabricated or mutated claim. In the appeal letters, 0.9% (Haiku) and 1.7% (Sonnet) of claims were flagged.

**Injected errors.** On 30 questions with Sonnet, one number that a researcher copied from its search results was raised in its notes before the writer saw them. 26 runs in each arm had a number to change.

| | Gate off | Gate on |
|---|---|---|
| Changed number in the final answer | 15 of 26 runs | 5 of 26 runs |
| Times the writer was sent back, per run | 0 | 0.96 |
| Seconds per run | 24.0 | 29.4 |
| Model calls per run | 7.2 | 8.2 |
| Tokens per run | 31,046 | 34,693 |

The detector flagged the changed number in 42 of the 52 runs.

**Detector accuracy.** Claude Opus 5.5 labeled 232 sampled claims against each run's sources without seeing the verdicts. These are model labels, not human ones. Weighted back to all 10,243 claims in the runs:

- 98.9% of the claims the tool passes check out.
- 58% of the claims it flags are real problems.
- It flags 66% of the claims the labels call problems.

Checking a run takes 36 to 76 ms and makes no model calls.

**Known gaps.**

- Mutated is the weakest verdict: 4 of 50 sampled mutated claims were changed copies. Many of the rest had no source at all, so the flag was right and the reason wrong (the acronym "EMPA" read as a misspelling of "EMA"). Others paired a small count with an unrelated number as a scale error ("three searches" and "300 mg/g").
- Counts of listed items ("four orders") read as fabricated, and a year in a claim about what the sources leave out ("no figures for 2025") can read as fabricated or mutated.
- A first round of labels showed most flags were wrong at the time. The fixes are in this release, and the numbers above come from a second sample drawn after them.

## Demo

[examples/appeal](https://github.com/sid732/citation-needed/tree/main/examples/appeal) is a LangGraph graph that writes an appeal for a denied insurance claim, using a synthetic patient record and a public coverage policy, with the gate in front of the letter.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest
```

See [CONTRIBUTING.md](https://github.com/sid732/citation-needed/blob/main/CONTRIBUTING.md) for the branch and pull request flow.

## License

[MIT](https://github.com/sid732/citation-needed/blob/main/LICENSE)
