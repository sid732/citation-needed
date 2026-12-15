# Appeal letter demo

A LangGraph graph that writes an appeal for a denied claim, with a citation gate in front of the letter.

The claim is for a continuous glucose monitor. The plan denied it because, it says, the records don't show the member is insulin-treated. The patient's record shows insulin prescriptions going back to 2016, so the letter has real facts to work with, and the report shows where each one came from.

## The graph

| Node | Job |
|---|---|
| supervisor | Picks the next agent and gives it an instruction. Routed with `Command`. |
| denial_reader | Reads the denial notice and reports the reason, codes, amounts and deadline. |
| chart_agent | Writes search queries, runs `search_chart` over the patient record, and reports what it found. |
| policy_agent | Same, with `search_policy` over the coverage policy. |
| writer | Drafts the letter from the three reports. It never sees the raw search results. |
| citation_gate | Checks the letter's claims. Sends the writer back with feedback up to twice, then stops for a person. |

The agents call their tools in graph code and get structured output by binding a JSON schema, so the graph works with chat models that have no tool calling.

## Run it

The runner uses the `claude` command-line tool, signed in with your own account:

```sh
uv run python -m examples.appeal.run --out appeal-run
```

Options: `--model` picks the model (passed to `claude --model`), `--config-dir` sets `CLAUDE_CONFIG_DIR`, and `--judge MODEL` turns on the model check. A run makes about 12 model calls, more when the gate sends the writer back. The letter is dated the day you run it; `run(today=...)` sets another date.

It prints the letter and the check of its last draft, and writes three files:

- `trace.jsonl`: the recorded run. `citation-needed check appeal-run/trace.jsonl` reads it.
- `report.html`: the letter with each sentence colored by its source, then the earlier agent messages and the sources.
- `letter.txt`: the letter. If the gate stopped and you answered `drop` or `edit`, this has your version, and the report shows the writer's last draft.

To use another model, pass any LangChain chat model to `run()` in `run.py`.

## Data

All of it is synthetic or public.

- `data/patient.json`: one patient from a [Synthea](https://github.com/synthetichealth/synthea) run, trimmed to 32 FHIR R4 resources: the patient, active conditions, insulin and blood pressure prescriptions, the September 7, 2026 visit, and lab results and vital signs from three visits. Synthea's numeric name suffixes are removed. Its HbA1c values are left out because they are not realistic.
- `data/denial.txt`: a sample denial notice from a fictional Medicare Advantage plan.
- `data/policy.md`: passages from the CMS Local Coverage Determination "Glucose Monitors" (L33822), a public domain document. The file names its source.
