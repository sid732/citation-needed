# Studies

The measurements behind the numbers in the main README. Results are in [RESULTS.md](RESULTS.md), and every number there is recomputed from the saved runs by `analyze.py`, with no model calls.

## What is here

| Path | What it is |
|---|---|
| `corpus/` | The closed corpus: `pages.jsonl.gz`, the script that built it, and its sources. See [corpus/README.md](corpus/README.md). |
| `research/` | The research graph, a target for Study 1 and the subject of Study 2. |
| `questions.jsonl` | The 50 questions. Each needs numbers, dates or names from more than one page. |
| `run.py` | Runs the graphs and saves each run's trace to `runs/`. |
| `label.py` | Reference labels for a sample of claims, written to `labels/`. |
| `analyze.py` | Reads `runs/` and `labels/`, writes `results.json` and `RESULTS.md`. |

## The research graph

A lead agent splits the question into two or three sub-questions. A researcher subagent answers each one: it writes search queries, runs a BM25 search over the corpus, and writes notes from the results. A writer answers the question from the notes, without the raw search results. With the gate on, `citation_gate` checks the writer's answer.

The design called for a deep-agent harness on a local model. The dev machine has 16 GB of RAM, so the studies use the fallback the design names: a research graph built in this repo, run through the `claude` command-line tool.

## Study 1: how often claims break

Each question runs once on Claude Haiku 5.5 and once on Claude Sonnet 5.5 with the gate off, and the appeal graph runs five times per model with its gate set to pass everything. The report counts the verdicts of the claims in each final answer and in the notes before it.

## Study 2: injected errors

Each of the first 30 questions runs twice on Claude Sonnet 5.5, with the gate off and on. In each run, one researcher's notes are changed before the next agent sees them: a number the researcher copied from its search results is raised by about 30 percent, or a year by three. The report gives how often the detector flags the changed number, how often it reaches the writer's first draft and the final answer, how many times the gate sends the writer back, and what the gate costs in time, model calls and tokens.

## Reference labels

`label.py` samples claims from the Study 1 runs, a fixed number per verdict so the rare verdicts get enough examples, and asks a stronger model than the ones being checked, Claude Opus 5.5, to label each one against the run's sources, without showing it the tool's verdict. These are model labels, not human ones.

There are two samples. The first, in `labels/dev/`, was labeled after the first full run of the studies. It showed that most claims the detector flagged were fine: section labels like "4A" read as numbers, years read as counts ("the Act of 1938 followed"), hedges that belonged to a neighboring number, acronyms whose spelled-out form was in the source. Those were fixed, with a unit test for each. The second sample, in `labels/test/`, was drawn after the fixes, from the same runs, leaving out every claim in the first. The accuracy in RESULTS.md comes from the test sample. Precision is per verdict. Recall is per label, weighted by how common each verdict is in the full set of claims, since the sample is not proportional.

Study 2 was run again after the fixes, so its gate is the released one.

## Running it again

```sh
uv run python -m studies.corpus.build            # only to rebuild the corpus
uv run python -m studies.run study1 --model claude-haiku-5-5
uv run python -m studies.run study1 --model claude-sonnet-5-5
uv run python -m studies.run study2 --model claude-sonnet-5-5 --limit 30
uv run python -m studies.label --model claude-opus-5-5     # writes labels/test/
uv run python -m studies.analyze
```

`run.py` and `label.py` skip work that is already saved, so the saved runs are reused unless you delete them. `--config-dir` sets `CLAUDE_CONFIG_DIR` for the `claude` tool.
