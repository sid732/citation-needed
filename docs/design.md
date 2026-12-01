# citation-needed: design

Status: draft, December 1, 2026. Nothing is built yet.

## Problem

In a multi-agent run, agents pass claims to each other. A claim can go wrong in three ways on the way to the final answer:

- **Fabricated:** it enters the run with no source. No tool result contains it.
- **Mutated:** it has a source, but it changed in transit. A page says "grew 13%", and the analyst writes "grew 31%".
- **Laundered:** an agent hedged it ("likely the market leader"), and a later agent states it as fact.

Checks on the final answer (groundedness against retrieved context) can tell you an answer is wrong. They can't tell you which agent broke it, or whether the claim came from a tool at all. `citation-needed` traces every checkable claim in a LangGraph run back through the handoffs to the tool result it came from, and it flags the claims that have no source.

## Scope of v0.1

### Capture

- A LangChain callback handler records a LangGraph run as JSONL: each agent message, each tool call and its result, and the LangGraph metadata (`langgraph_node`, `langgraph_step`, checkpoint namespace) that says which node and which subgraph produced it.
- It works on any LangGraph graph, including subagents inside a deep-agent harness.
- An alternate reader builds the same trace after the fact from checkpoint history (`get_state_history`), for graphs that keep messages in state.
- The trace format is plain JSONL, so adapters for other frameworks can come later.

### Claims

v0.1 checks only claims with an anchor that can be matched without a model:

- numbers and percentages
- money
- dates and durations
- codes (ICD-10, CPT, LOINC)
- named organizations, drugs and products
- quoted strings

Extraction is deterministic: patterns plus normalization, so "$4.2 million" and "4,200,000 dollars" compare equal, and so do "13 percent" and "13%". A claim is the value, its unit and the words around it. Common values like "2" or "2024" appear everywhere, so a match needs the same value and at least one shared anchor word within a small window.

Claims with no anchor ("the patient tried physical therapy first") are out of scope for v0.1.

### Verdicts

For each claim in each agent message, the tracer looks backward through the run:

| Verdict | Meaning |
|---|---|
| grounded | The value appears in a tool result that came before this message. |
| relayed | It came from an earlier agent message whose claim is grounded. |
| computed | It is arithmetic on grounded values (sum, ratio, percent change). The tracer recomputes it, and it counts as attested when the numbers match within a tolerance. |
| mutated | The nearest match in context has a different value: transposed digits, a scale or unit change, a shifted date. |
| laundered | The source agent hedged it ("likely", "about", "may", "estimated"), and a later message drops the hedge. |
| fabricated | No source, no relay, no computation. Reported as `[citation needed]`. |

When no exact match exists, an optional model check asks whether any source passage supports the claim in other words ("half" for 50%). Those calls are capped per run, and the report says how many claims needed one.

### Output

- **Terminal report** in the style of a linter: verdict, claim, where it first appeared, and the nearest source.
- **HTML report:** the final text with each sentence colored green (sourced), amber (laundered or computed) or red (fabricated or mutated). Hovering a sentence shows its chain back to the tool result.
- **JSON** for CI, with an exit code that fails on the verdicts listed in `fail_on`.

### Gate

`citation_gate` runs after an agent node.

- If a new claim is fabricated or mutated, the gate returns a `Command` that sends the agent back with "cite or remove" feedback, up to N retries.
- After that, it calls `interrupt()` so a person can approve, edit or drop the claim.
- With the gate off, the tracer only reports.

### OKF export (v0.2)

Grounded claims can be written as an Open Knowledge Format bundle. Each claim becomes a concept that uses `sources` entries and per-claim footnotes.

- `verified` is set to `process:citation-needed`, which is the machine-confirmed tier.
- A claim a person approved at the gate gets a `human:` verification, which is the human-reviewed tier.

### Not in v0.1

- Whether a source is true. The tool checks that a claim has a source, not that the source is right.
- Claims without anchors.
- Frameworks other than LangGraph.

## Demo: an insurance appeal letter

A LangGraph `StateGraph` writes an appeal for a denied claim. All of its inputs are synthetic or public:

- **Patient record:** Synthea FHIR R4.
- **Denial letter:** a template.
- **Coverage policy:** a CMS Local Coverage Determination, which is public domain.

| Node | Job |
|---|---|
| supervisor | Picks the next agent and gives it an instruction (structured output, routed with `Command`). |
| denial_reader | Pulls the denial reason, codes, dates and plan out of the letter. |
| chart_agent | Finds the matching facts in the patient record. |
| policy_agent | Finds the policy criteria that apply, using BM25 over the policy's sections. |
| writer | Drafts the letter. |

The HTML report marks each sentence of the letter with its source: the record, the policy or the denial. Any sentence with no source gets `[citation needed]`.

## Model backends

- **`claude` command-line tool:** structured output via `--json-schema`. This runs the demo graph. It has no native tool calling, so the demo's nodes call their tools in graph code, and the model returns structured decisions.
- **Ollama:** a local model with native tool calling. This runs the deep-agent harness, which needs a tool-calling chat model. The dev machine has 16 GB of RAM, so this means a model of about 8B parameters.
- **Anthropic API:** supported in config, but not used by default.

## Measurement

### Study 1: how often claims break

- **Targets:** the appeal graph, and a deep-agent research setup with subagents.
- **Corpus:** a closed corpus of about 300 public pages, from CMS, CDC, FDA and Wikipedia (CC BY-SA, with attribution). A local BM25 search tool serves the pages. Every true claim must then trace to the corpus, every run is reproducible, and no search API is needed.
- **Questions:** 50.
- **Reported:** the share of anchored claims in the final answers, per verdict and per model.

### Study 2: injected errors

- One false claim is placed in agent k's message.
- **Measured:**
  - how often it reaches the final answer with the gate off, and with it on
  - how many retries the gate needs
  - the detector's recall on the injected claims
  - what the gate costs in time and tokens

### Detector accuracy

- **Unit fixtures:** hand-built traces with known verdicts.
- **Reference labels:** 300 sampled claims, labeled blind by a stronger model than any model being checked. These are model labels, and the report says so.
- **Reported:**
  - precision and recall per verdict
  - the share of claims settled without a model call
  - the cost of checking a run

## Milestones

| Week | Dates | Work |
|---|---|---|
| 1 | Dec 1 to 7 | Trace capture and the JSONL schema. Claim extraction and normalization. Matching. The grounded, relayed, fabricated and mutated verdicts. Terminal report. Fixture tests. |
| 2 | Dec 8 to 14 | The appeal demo graph. The computed and laundered verdicts. The model fallback check. HTML report. Gate with retries and `interrupt()`. |
| 3 | Dec 15 to 21 | Closed corpus and the deep-agent runs. Studies 1 and 2. Reference labels. README with the measured numbers. Version 0.1.0 on PyPI. |

## Risks

- **A small local model may not finish deep-agent tasks.** Fallback: a research graph built in this repo, run through the CLI backend.
- **False matches on common values.** The anchor-word rule handles this, and fixture tests cover it.
- **Trace size on long runs.** Store tool results once and refer to them by id.
- **Licenses:**
  - Synthea is Apache 2.0, and its output is synthetic.
  - CMS documents are public domain.
  - Wikipedia text needs attribution and the same license.

## Open questions

- Which model, and how many calls per run, for the fallback check.
- Whether the closed corpus is checked into the repo, or fetched by a script.
