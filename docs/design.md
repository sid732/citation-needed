# citation-needed: design

Status: December 1, 2026, updated December 18. Version 0.1.0 does what this document describes, except where a section says otherwise. The measured results are in [studies/RESULTS.md](../studies/RESULTS.md).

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
- `TraceRecorder.add_source()` records text the agents read that didn't come through a tool, such as a file loaded in graph code.
- A model reply with no text and only tool calls is skipped by default, because tool arguments are mostly search queries, not statements. Agents that answer through structured output built on tool calling need `TraceRecorder(tool_calls=True)`.

### Trace format

The first line is a header: `{"format": "citation-needed-trace", "version": 1}`. Every line after it is one event:

| Field | Meaning |
|---|---|
| `seq` | Order in the run, from 0. |
| `kind` | `input`, `tool`, `retriever` or `message`. Everything except `message` counts as a source. |
| `node` | The node that produced it, with parent graphs joined by `/`: `writer/draft`. |
| `step` | The LangGraph step. |
| `name` | The tool or retriever name, or the message's `name`. |
| `text` | The text. JSON text is read as JSON, so keys sit next to their values. |

Missing fields are left out.

### Claims

v0.1 checks only claims with an anchor that can be matched without a model:

- numbers and percentages
- money
- dates and durations
- codes (ICD-10, CPT, LOINC)
- named organizations, drugs and products
- quoted strings

Extraction is deterministic: patterns plus normalization, so "$4.2 million" and "4,200,000 dollars" compare equal, and so do "13 percent" and "13%", and "6 weeks" and "42 days". A claim is the value, its unit and the words around it. Common values like "2" or "2024" appear everywhere, so a match needs the same value and at least one shared anchor word within a small window. The anchor words are up to 8 words on each side, in the same sentence, minus stopwords. A shared unit counts as an anchor.

Some values are rare enough that the value alone is a match, with no anchor needed: codes and identifiers, quoted strings, names, full dates, and numbers with three or more significant digits.

Names are capitalized words that the run never writes in lowercase, plus acronyms and mixed-case words like "HbA1c". A capitalized word at the start of a sentence counts only if the run also capitalizes it mid-sentence. A short list of words that are capitalized for other reasons ("Dear", "Dr", month names) never counts.

Values inside a quoted string are not checked separately. The quote is checked as a whole.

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

The checks run in that order of preference: a source first, then a relay, then arithmetic, then a near miss. When several sources have the value, an unhedged one wins.

A hedge counts only next to the claim. Value hedges ("about", "roughly", "nearly", "up to", "~") must sit within three words before the value. Claim hedges ("likely", "may", "might", "could", "estimated", "reportedly") count within eight words before or four after. "May" the month never counts.

Computed values need operands that each share an anchor word with the claim. The tracer tries sums, differences, shares and percent changes of pairs, and accepts a result within half the claim's last digit.

A mutated value needs a nearby claim of the same kind with the same anchors. Known slips are swapped digits, a value off by a power of ten, a changed unit, a shifted or swapped date, a date more precise than its source, one changed character in a code, a misspelled name, and a reworded quote. These need one shared anchor word. Any other different value needs two, so a new number in the same sentence isn't called a changed copy of an old one.

When no exact match exists, an optional model check asks whether any source passage supports the claim in other words ("half" for 50%). It runs only on claims that would otherwise be fabricated. The model gets the five source sentences that share the most words with the claim and names the one that supports it, or none. Calls are capped at 20 per run by default, and the report says how many claims needed one.

### Output

- **Terminal report** in the style of a linter: verdict, claim, where it first appeared, and the nearest source.
- **HTML report:** one self-contained file. The final text has each sentence colored green (sourced or relayed), blue (computed), amber (laundered) or red (fabricated or mutated), by its worst claim. Each claim links to an entry that quotes its source, and the quote links to the source text. Earlier agent messages and the sources follow, folded.
- **JSON** for CI, with an exit code that fails on the verdicts listed in `fail_on` (default: fabricated, mutated and laundered).

### Gate

`citation_gate` runs after an agent node.

- It reads the run from the `TraceRecorder` in the graph's callbacks, or from the messages in state when there is none, and checks the agent's latest message.
- If a claim gets a verdict in `fail_on` (default: fabricated, mutated, laundered), the gate returns a `Command` that sends the agent back with feedback: each claim, its verdict and what the source says, "use the value your sources give, keep their hedge, or remove the claim", and a request for the whole revised answer with no notes about the changes. Without that last part, models tend to argue with the feedback inside the answer. It does this up to `max_retries` times (default 2).
- After that, it calls `interrupt()` with the problem claims. A person resumes with `"approve"`, `"drop"` (removes the sentences that hold them) or `{"edit": text}`. With `ask_human=False` it moves on instead.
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

- **Patient record:** one Synthea FHIR R4 patient, trimmed to 32 resources. She has type 2 diabetes with kidney disease and insulin prescriptions since 2016.
- **Denial letter:** a sample notice from a fictional Medicare Advantage plan. It denies a continuous glucose monitor and its supplies because the records "do not show that the member is insulin-treated".
- **Coverage policy:** passages from the CMS Local Coverage Determination "Glucose Monitors" (L33822), which is public domain.

| Node | Job |
|---|---|
| supervisor | Picks the next agent and gives it an instruction (structured output, routed with `Command`). |
| denial_reader | Pulls the denial reason, codes, dates and plan out of the letter. |
| chart_agent | Finds the matching facts in the patient record. |
| policy_agent | Finds the policy criteria that apply, using BM25 over the policy's sections. |
| writer | Drafts the letter from the other agents' reports, without the raw search results. |
| citation_gate | Checks the letter, and sends it back or stops for a person. |

The HTML report marks each sentence of the letter with its source: the record, the policy or the denial. Any sentence with no source gets `[citation needed]`. Fixture tests run the whole graph with a scripted model, including a draft the gate sends back.

## Model backends

- **`claude` command-line tool:** structured output via `--json-schema`. This runs the demo graph. It has no native tool calling, so the demo's nodes call their tools in graph code, and the model returns structured decisions.
- **Ollama:** planned for a deep-agent harness on a local model with native tool calling. Not used: the dev machine has 16 GB of RAM, and the studies use the fallback under Risks instead, a research graph run through the command-line tool.
- **Anthropic API:** supported in config, but not used by default.

## Measurement

### Study 1: how often claims break

- **Targets:** the appeal graph, and a research graph with a lead agent and researcher subagents. This is the fallback under Risks. The deep-agent harness would have needed a local model of about 8B parameters, and the risk that it would not finish the tasks was not worth taking in one week.
- **Corpus:** a closed corpus of 318 public pages: 208 Wikipedia articles (CC BY-SA, with attribution), 60 MedlinePlus health topics and 50 FDA drug labels from openFDA. CMS and CDC pages refused scripted downloads, so MedlinePlus and openFDA, which both have APIs, took their place. A local BM25 search tool serves the pages. Every true claim must then trace to the corpus, every run is reproducible, and no search API is needed. The corpus is checked in, with the script that built it.
- **Questions:** 50.
- **Models:** Claude Haiku 5.5 and Claude Sonnet 5.5, through the `claude` command-line tool.
- **Reported:** the share of anchored claims in the final answers, per verdict and per model.

### Study 2: injected errors

- In each run, one researcher's notes are changed before the next agent reads them: a number the researcher copied from its search results is raised by about 30 percent, or a year by three. The first or second researcher is chosen, alternating by question.
- Thirty questions, each run with the gate off and on, on Claude Sonnet 5.5.
- **Measured:**
  - how often it reaches the final answer with the gate off, and with it on
  - how many retries the gate needs
  - the detector's recall on the injected claims
  - what the gate costs in time and tokens

### Detector accuracy

- **Unit fixtures:** hand-built traces with known verdicts.
- **Reference labels:** up to 300 sampled claims, a fixed number per verdict, labeled blind by Claude Opus 5.5 against the run's sources. These are model labels, and the report says so. A first sample was used to find and fix mistakes in the detector. The reported numbers come from a second sample, drawn after the fixes, that leaves out every claim in the first.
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
- **Reworded relays lose their anchors.** "Revenue grew 13%" copied as "growth of 13%" shares no anchor word after stemming, so the copy reads as fabricated. Possible fixes are synonym pairs or the model fallback.
- **Visibility.** A tool result counts as a source for every later message, even one from a parallel branch that never saw it.
- **Trace size on long runs.** Store tool results once and refer to them by id.
- **Licenses:**
  - Synthea is Apache 2.0, and its output is synthetic.
  - CMS documents are public domain.
  - Wikipedia text needs attribution and the same license.

## Open questions

- Which model, and how many calls per run, for the fallback check. Still open: the studies measure exact matching alone, so their numbers show what the free path catches.
- Whether the closed corpus is checked into the repo, or fetched by a script. Settled: it is checked in (1.7 MB, gzipped) with the script that built it, so a claim can be checked against the exact text the runs saw.
