# Results

Made by `uv run python -m studies.analyze` from the saved runs.

## Study 1: how often claims break

Share of claims in each run's final answer, by verdict. Gate off.

| Model / target | Runs | Claims | grounded | relayed | computed | laundered | mutated | fabricated | Runs with a bad final claim |
|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5/research | 50 | 1151 | 95.9% | 1.6% | 0.0% | 0.1% | 1.0% | 1.5% | 15 of 50 |
| claude-haiku-5-5/appeal | 5 | 232 | 98.7% | 0.4% | 0.0% | 0.0% | 0.0% | 0.9% | 2 of 5 |
| claude-sonnet-5-5/research | 50 | 1451 | 95.7% | 1.7% | 0.0% | 0.4% | 1.0% | 1.2% | 15 of 50 |
| claude-sonnet-5-5/appeal | 5 | 234 | 96.6% | 1.7% | 0.0% | 0.0% | 0.0% | 1.7% | 3 of 5 |

Checking a run took 36 to 76 ms, with no model calls. The runs themselves made 6.9 to 10.0 model calls each.

Agent notes before the final answer:

| Model / target | Claims | grounded | relayed | computed | laundered | mutated | fabricated |
|---|---|---|---|---|---|---|---|
| claude-haiku-5-5/research | 2462 | 96.5% | 0.0% | 0.1% | 0.2% | 0.9% | 2.2% |
| claude-haiku-5-5/appeal | 892 | 90.7% | 0.3% | 0.6% | 0.0% | 0.8% | 7.6% |
| claude-sonnet-5-5/research | 3011 | 95.9% | 0.2% | 0.2% | 0.1% | 0.9% | 2.8% |
| claude-sonnet-5-5/appeal | 810 | 96.4% | 0.1% | 0.6% | 0.0% | 0.4% | 2.5% |

## Study 2: injected errors

One number a researcher copied from its search results is changed in its notes.

| Model | Gate | Runs | Detector recall | In first draft | In final answer | Retries | Seconds | Model calls | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | gate off | 26 | 84.6% | 57.7% | 57.7% | 0.0 | 24.0 | 7.2 | 31,046 |
| claude-sonnet-5-5 | gate on | 26 | 76.9% | 69.2% | 19.2% | 0.96 | 29.4 | 8.2 | 34,693 |

## Detector accuracy against reference labels

A model labeled each sampled claim against the run's sources. It saw the claim, the sentence it is in and the sources, but not the tool's verdict. These are model labels, not human ones.

### Test sample (claude-opus-5-5)

232 claims from the Study 1 agent messages, a fixed number per verdict, none of them in the dev sample. Shares are weighted back to all 10,243 claims in those messages.

- Flagged claims (fabricated, mutated or laundered) that the labels call a problem: 58.3%
- Problem claims that the tool flags: 65.5%
- Passed claims that the labels say check out: 98.9%

| Tool verdict | Sampled | Precision |
|---|---|---|
| grounded | 90 | 98.9% (89 of 90) |
| relayed | 32 | 93.8% (30 of 32) |
| computed | 0 | n/a |
| laundered | 5 | 0.0% (0 of 5) |
| mutated | 50 | 8.0% (4 of 50) |
| fabricated | 55 | 65.5% (36 of 55) |

| Reference label | Labeled | Recall, weighted |
|---|---|---|
| supported | 164 | 98.6% |
| computed | 6 | 10.8% |
| hedge_dropped | 0 | n/a |
| changed | 4 | 100.0% |
| unsupported | 58 | 54.6% |

### Dev sample (claude-opus-5-5)

274 claims, labeled the same way, were used to find and fix mistakes in the detector before the test sample was drawn, so they are not a fair measure of it. Unweighted, flagged claims that the labels call a problem went from 11.9% before the fixes to 30.6% after them. 20 of the claims are no longer extracted at all, mostly labels like "4A" read as numbers.

