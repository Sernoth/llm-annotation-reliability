# CLAUDE.md

Guidance for Claude Code when working in this repository.

**Current task:** implement the calibration (validation) phase described in `docs/implementation_plan.md`. That plan has the file layout, config, prompts format and step order. This file has the rules that hold for the whole project.

## What this code does

Tests whether an LLM's **self-consistency** (agreement across repeated runs) predicts whether its label is correct, and whether that can be used to route annotation decisions: accept confident model decisions, send the rest to a human.

The pipeline:

```
gold items → LLM runs (models × prompts × reruns) → per (item, label) signals
           → correctness vs gold → AUROC / AURC with bootstrap CIs → routing curve
```

## Data

Both tasks are Polish and **multi-label**: an item can have several labels or none.

| | SemEval-2023 Task 3, Polish, subtask 3 | MIPD |
|---|---|---|
| Unit | paragraph | article |
| Labels | 23 persuasion techniques | 11 manipulation techniques |
| Splits with gold | train 2,310, dev 800 (test has no gold, so it is not used) | train 10,749, val 3,086, test 1,521 |
| Items with no label | ~47% | ~76% |
| Length (train, words) | median 40, max 615 | median 544, max 25,018 |
| Source | from task organisers (restricted) | github.com/ArkadiusDS/MIPD |

- Use the **official label names** from each dataset (e.g. "Doubt", not "Casting Doubt").
- Many labels are rare (under 1%), so code must handle labels with very few or zero positives in a sample without crashing (e.g. AUROC undefined).
- SemEval items need their **source article ID**: the bootstrap is clustered by article. The calibration sample is drawn per paragraph (stratified), so it spans many articles.
- **Long texts are removed, never truncated.** Items longer than `max_text_tokens` (config; counted with each model's tokenizer, maximum taken) are dropped before sampling. Report how many were removed and their label distribution.

### Data handling (hard constraints)

- **Never commit SemEval data**, raw or processed. Never commit modified MIPD data.
- **Raw model outputs go to a private directory outside git**, because prompts contain real manipulative content. Only prompts, code, item-ID lists and aggregate results are committed.
- Data and output paths must be in `.gitignore`. Check `git status` before committing.

## Models

- `speakleash/Bielik-11B-v3.0-Instruct`
- `CYFRAGOVPL/PLLuM-12B-instruct-2412`
- `google/gemma-3-12b-it`

About 11–12B parameters each. All runs, local and on the cluster, use Hugging Face `transformers` only (bf16 on the cluster GPUs; needed for decision-token log-probabilities). Do not use Ollama or quantised models anywhere, and remove or ignore existing Ollama code. Local tests use the `mock` and `tiny` models on CPU.

## Item samples

- **Calibration:** 200 SemEval train paragraphs (stratified paragraph sample across many articles; article IDs kept for the bootstrap) + 200 MIPD val articles (stratified).
- **Evaluation:** SemEval-PL dev (800 paragraphs) + stratified sample of 1,000 MIPD test articles.
- Sample IDs are fixed and saved to a file once, then reused by every run (they are shared with a second team).
- Prompt selection, aggregation rules and thresholds use **only calibration data**, and are frozen before any evaluation run.

## Prompts

- All prompts are in Polish and live in `prompts/` (never hard-coded).
- 3 types: **A** technique names only, **B** names + official annotation definitions, **C** names + worked examples (few-shot).
- Each type has one Polish instruction text, run with two label languages:
  - **v1** original English label names and original English definitions
  - **v2** byte-identical instruction text + Polish label names and Polish definitions (translations verified by the team)
- **Few-shot examples (type C):** per dataset, one shared example with no technique, one example per technique whose only gold label is that technique, and one shared example with two techniques (SemEval 25, MIPD 13). As short as possible, listed by ID only in `prompts/fewshot.yaml` (texts are loaded from the raw data, never committed). Example answers show gold decisions only, no confidence. **No leakage:** examples come from the train splits only; SemEval example articles are removed from the calibration pool (drawn from as few articles as possible); nothing from the evaluation splits.
- **Calibration phase: all 6 prompts.** At its end, 3 prompts (one per type: English or Polish label names) are selected by majority-vote macro-F1 averaged over models and datasets, never by AUROC or another confidence-signal metric. They are written to `prompts/selected.txt`.
- **Evaluation phase: only the 3 prompts in `prompts/selected.txt`.**

## Generation

- Per (model, prompt, item): **5 sampled outputs** (T=0.7, top-p=0.95) + **1 greedy** output.
- Seeds fixed and logged; the seed depends only on the item, so it is the same across models and prompts. Same decoding settings across all configurations.
- Output format: compact JSON, numeric label id → `[decision, confidence]`, e.g. `{"1":[0,90],"2":[1,65]}`. Decision is 0/1, confidence 0–100.
- Log per generation: model, prompt ID, item ID, seed, decoding params, raw text, parsed output, parse errors, input/output token counts, generation time, and log-probs of the decision tokens.
- Scale: calibration 400 items × 6 prompts × 6 = 14,400 generations per model; evaluation 1,800 items × 3 prompts × 6 = 32,400 per model. Runs must be resumable (skip what is already done) and keep a record of failures.
- **Runtime and memory are measured, not estimated:** wall time, tokens/s, peak GPU memory, peak RAM, GPU model, node and Slurm job ID. Any extrapolation is labelled as such.

## Signals (per item–label pair)

The prediction is the **majority vote of the 5 sampled reruns** within a prompt. Every signal scores the correctness of that same decision:

- **Self-consistency:** fraction of reruns agreeing with the majority (main signal)
- **Decision-token log-probability:** only the binary decision tokens, not the confidence or JSON tokens
- **Mean verbalised confidence**
- **Label entropy across prompt variants** (over the 3 selected prompts for anything used in evaluation)
- **Cross-model agreement**
- **Label prior:** per-label correctness rate estimated on calibration data
- **Random routing**

## Evaluation

- Correctness = majority decision equals gold, per item–label pair.
- AUROC of each signal for predicting correctness, per model, dataset and prompt (pooled over labels; not per label, since most labels have only a few positives). Positive and negative gold are reported separately.
- Also: macro-F1, micro-F1, per-label F1, risk–coverage curve (AURC), and ECE for signals that are probabilities.
- Item-level F1 = 1 when both predicted and gold label sets are empty.
- 95% CIs from 1,000 bootstrap resamples, **clustered by source article**.
- Error analysis output: at least 20 misclassified examples, exported for manual grouping (keep in the private directory).

## Routing

- Accept decisions with signal ≥ threshold. Replace the rest with gold, which simulates perfect human correction.
- Plot hybrid macro-F1 against decision coverage.
- An item needs review if **any** of its labels is deferred. Report the number and share of items needing review; the conversion to human hours is done later in the report, not in code.
- Thresholds and the operating point are chosen on calibration data (3 selected prompts only).

## Not decided yet: ask, don't pick

- **Primary metric and success threshold.** The implementation plan treats AUROC of each signal for predicting correctness as primary; the success margin over the log-prob baseline is not set.
- **Operating-point rule** (e.g. highest coverage where hybrid macro-F1 stays within X of full human annotation).

## Out of scope

- Fine-tuning any model.
- Generating synthetic disinformation.
- Attributing campaigns to actors or states.

## Reproducibility requirements

- A README that lets someone else run one experiment end to end, plus a description of the folder structure.
- Hyperparameters, preprocessing steps, seeds, library versions and the exact commands for the main experiment, all recorded.
- Configs in files, not hard-coded. Every reported number must say which data split it comes from.
- All code comments, docstrings and README text in English.
- Code is licensed GNU GPL v3.0.

---

## Behavioural guidelines

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
