# Implementation plan: validation (calibration) run, self-consistency project

**For:** Claude Code
**Project:** *Is LLM self-consistency a usable signal for routing annotation work?* (team idczak_twardowski_wnek)
**Scope of this plan:** the validation/calibration part only, with 200 stratified items per dataset. All 6 prompts are run **only** in this phase; its last step selects **3 prompts** for the held-out evaluation (800 SemEval dev + 1,000 MIPD test), which reuses the same code with a different split file and `--prompts` set to the 3 selected ids.

---

## 0. Ground rules for the code

- **Simple, flat and readable.** Use plain functions in a few scripts. Do not add class hierarchies, plugin systems, config frameworks (no Hydra), async, multiprocessing or logging frameworks; use `print` with flush. One person should be able to read the whole codebase in 30 minutes.
- **Easy to change.** Every experimental setting lives in `config.yaml`. Every prompt text and label name lives in `prompts/`. Changing a prompt, a model, the sample size or the length limit must not require touching Python code.
- **All code comments, docstrings, variable names and README text are in English.** Only the prompt texts and Polish label names are in Polish.
- **Measured, not estimated.** Runtime and memory figures come from measurements taken during the run. Anything extrapolated (for example, the full-run budget) is labelled as an extrapolation.
- **Resumable.** A job killed by the Slurm time limit can be resubmitted and continues where it stopped.
- **Data safety.** The SemEval data is RESTRICTED (no redistribution). The raw model outputs contain manipulative content. `data/raw/`, `data/splits/*.jsonl` (they contain text) and `outputs/` are git-ignored. Only code, prompts, item-ID lists and aggregate results are committed.

## 1. Interpretation of the requirements (confirm with the team)

| Requirement | How this plan implements it |
|---|---|
| "first 200 items from each dataset (stratified split)" | Calibration sets from the Phase-1 plan: **200 SemEval-PL *train* paragraphs** (sampled by source article) and **200 MIPD *validation* articles**, both stratified by label. Fixed seed. Item IDs are saved so the sibling team can use the same items. |
| "6 prompts in Polish" | The 3 prompt **types** from the Phase-1 report: **A** names only, **B** names + official annotation definitions, **C** paraphrased annotation rubric. Each type has one Polish instruction text, run twice: **v1** with the original **English** label names and **v2** with the identical text and **Polish** label names. 3 types × 2 = 6 prompts. v1 vs v2 isolates the label-language effect. |
| "we will choose 3 prompts out of that" | The 6 prompts are calibration-only. `evaluate.py` ranks them and writes the **3 selected prompts** (one per type) to `prompts/selected.txt`; see §7.3. Only those 3 go into the held-out evaluation. |
| "report all metrics mentioned in the phase 1 plan" | See §7: macro-, micro- and per-label F1, Spearman (item consistency vs item F1), AUROC (overall, per label, gold-positive vs gold-negative), AURC, ECE, 1,000× article-level bootstrap 95% CIs, routing curves with item-level workload (items needing review), and errors among accepted positive/negative predictions. All signals: self-consistency, decision-token log-probability, verbalised confidence, cross-prompt entropy, cross-model agreement, label prior and random. |
| "inference time, hardware, memory – measured" | See §6: wall time per model load / per call / total, tokens/s, peak GPU memory (allocated + reserved), peak CPU RSS, GPU model, driver/CUDA, node name and Slurm job ID, all written to `run_info.json` per job. |
| "too long articles are removed" | Items whose text exceeds `max_text_tokens` (counted with **each** of the three model tokenizers, maximum taken) are **removed before sampling**, never truncated. This answers the Phase-1 reviewer's truncation concern. The number removed and their label distribution are reported. |
| Decoding | Per (model, prompt, item): 5 samples at T=0.7, top-p=0.95, plus 1 greedy output. The seed depends only on the item, so it is identical across models and prompts. |

## 2. Repository layout

The code goes into the team folder of the course repo (`NLP-2026W/idczak_twardowski_wnek/code/`):

```
code/
  README.md                 # how to reproduce one result (Phase-2 criterion 2.6)
  requirements.txt
  config.yaml               # ALL settings
  .gitignore                # data/raw, data/splits/*.jsonl, outputs/, slurm_logs/, hf_cache/
  prompts/
    prompts.yaml            # the 6 prompt templates (Polish)
    labels.yaml             # per dataset: label ids, raw keys, EN/PL names, PL definitions, PL rubric
  prepare_data.py           # load -> filter long -> stratified sample -> data/splits/
  llm.py                    # load model, generate (samples + greedy), decision log-probs, measurements; mock backend
  parse_output.py           # parse model output -> per-label decision/confidence + char offsets
  run_inference.py          # main loop, resumable, writes outputs/raw/...
  metrics.py                # pure metric functions (auroc, aurc, ece, bootstrap, routing curve)
  evaluate.py               # builds the decision table, computes all signals + metrics -> results/
  slurm/
    setup_env.sh            # one-time venv creation on the login node
    download_models.py      # pre-download models into HF_HOME on the login node
    run_model.sh            # sbatch script, one job per model
  data/
    raw/                    # git-ignored; SemEval and MIPD as obtained
    splits/                 # *_calibration.jsonl (ignored), *_calibration_ids.txt (committed)
  outputs/                  # git-ignored, private: raw generations + run_info
  results/                  # committed: aggregate CSVs + plots only
```

`requirements.txt` (pin the versions after the first working install): `torch`, `transformers>=4.50` (Gemma-3), `accelerate`, `pandas`, `numpy`, `scikit-learn`, `scipy`, `pyyaml`, `psutil`, `matplotlib`, `tqdm`.

## 3. `config.yaml`

```yaml
seed: 2026
calib_size: 200
max_text_tokens: 4000        # items longer than this (max over the 3 tokenizers) are removed; set from EDA (e.g. ~95th pct of MIPD)
n_samples: 5
temperature: 0.7
top_p: 0.95
max_new_tokens_per_label: 10  # max_new_tokens = 40 + n_labels * this value

models:                       # short name -> HF id (verify the exact ids and licences)
  bielik: speakleash/Bielik-11B-v3.0-Instruct
  pllum: CYFRAGOVPL/PLLuM-12B-chat
  gemma: google/gemma-3-12b-it
  tiny: Qwen/Qwen2.5-0.5B-Instruct   # local smoke tests only
  mock: mock                         # no model, random valid outputs, tests the pipeline

data:
  semeval_dir: data/raw/semeval2023/pl
  mipd_dir: data/raw/mipd

bootstrap_n: 1000
routing_coverage_step: 0.05
```

Every script takes `--config config.yaml` and small CLI overrides used in tests: `--limit N` (first N items), `--n-samples K`, `--prompts A_v1,B_v2`, `--dataset semeval|mipd|all`.

## 4. Prompts (`prompts/`)

### 4.1 `labels.yaml`

One section per dataset:

```yaml
semeval:
  unit_pl: "akapit artykułu prasowego"
  labels:
    - id: 1
      raw: "Name_Calling-Labeling"      # exactly as in the dataset files
      name_en: "Name Calling or Labeling"
      name_pl: "..."                     # Polish translation, reviewed by the team
      def_pl: "..."                      # Polish translation of the official guideline definition
      rubric_pl: "..."                   # paraphrased rubric in Polish (prompt type C)
    # ... 23 labels
mipd:
  unit_pl: "artykuł internetowy"
  labels:
    - id: 1
      raw: "CHERRY_PICKING"              # whatever the MIPD files use
      name_en: "Cherry picking"
      # ... 11 labels
```

Use the **official** label names (the Phase-1 review flagged "Doubt" vs "Casting Doubt" and "Emotional content" vs "appeal to emotion"). Claude Code drafts the Polish translations, definitions and rubric paraphrases from the SemEval-2023 guidelines and the MIPD annotation guidelines and marks every one as `# TODO review` for the team.

### 4.2 `prompts.yaml`

Six entries:

| id | type | labels |
|---|---|---|
| A_v1 / A_v2 | A: names only | EN / PL |
| B_v1 / B_v2 | B: names + official definitions | EN / PL |
| C_v1 / C_v2 | C: paraphrased rubric | EN / PL |

Each entry holds `id`, `type` (A/B/C), `label_lang` (en/pl), `label_field` (`none`, `def_pl` or `rubric_pl`) and a `template`. The `template` text of `X_v1` and `X_v2` must be byte-identical (a check in `run_inference.py` asserts it at start-up). Templates are identical across datasets; only `{unit}`, `{labels_block}` and `{text}` change. Placeholders are filled with `str.replace`, **not** `str.format`, so the JSON braces in the template need no escaping.

Example (A_v2 = names only, Polish labels):

```yaml
- id: A_v2
  type: A
  label_lang: pl
  label_field: none
  template: |
    Jesteś ekspertem w analizie technik perswazji i manipulacji w tekstach w języku polskim.
    Przeczytaj poniższy tekst ({unit}) i dla każdej z wymienionych technik zdecyduj, czy występuje w tekście.

    Techniki:
    {labels_block}

    Tekst:
    """
    {text}
    """

    Odpowiedz wyłącznie obiektem JSON, bez żadnego innego tekstu. Kluczem jest numer techniki,
    a wartością lista [decyzja, pewność]: decyzja to 1 (technika występuje) lub 0 (nie występuje),
    pewność to liczba całkowita od 0 do 100 oznaczająca, jak pewny jesteś tej decyzji.
    Podaj odpowiedź dla wszystkich technik. Przykład: {"1": [0, 90], "2": [1, 65]}
```

`labels_block` is built in code: `"{id}. {name}"` for type A and `"{id}. {name}: {def_pl or rubric_pl}"` for types B and C, where `name` is `name_en` or `name_pl` according to `label_lang`. A_v1 uses the **same template text** as A_v2 with `label_lang: en`. Only the label names differ, which makes the EN-vs-PL comparison clean. The definitions and rubric texts are in Polish in every variant; only the label names switch language.

**Why numeric keys and the compact `[decision, confidence]` format:** parsing does not depend on the label language, the output is about 8 tokens per label (generation time is dominated by output length), and the decision digit is a single token whose log-probability is easy to locate.

The whole prompt goes into a **single user message** (no system message), because Gemma-3's chat template has no separate system role. Apply `tokenizer.apply_chat_template(..., add_generation_prompt=True)`.

## 5. Data preparation (`prepare_data.py`)

1. **Load** both datasets into one common format: `item_id, article_id, text, labels (list of label ids)`. For MIPD, `article_id = item_id`. For SemEval, `item_id = f"{article_id}_{paragraph_no}"`. Reuse the loading logic from the team's EDA notebook; map raw label strings to ids through `labels.yaml` and fail loudly on unknown labels.
   - SemEval: the **train** split, Polish only.
   - MIPD: the **validation** split.
2. **Filter long texts:** compute the token count with all three model tokenizers (tokenizers only, no GPU; `tiny`/`mock` are skipped) and remove items with `max_count > max_text_tokens`. Print and save the number removed and the label distribution of removed vs kept items (`results/{dataset}_length_filter.csv`).
3. **Stratified sample of `calib_size` items** (fixed seed):
   - Stratification key per item = its **rarest** label (by training frequency), or `"none"` if unlabeled. Keys with fewer than 2 items are merged into `"rare"`. This is a simple, understandable proxy for multi-label stratification.
   - MIPD: `train_test_split(..., train_size=200, stratify=key)`.
   - SemEval (grouped by article): `StratifiedGroupKFold(n_splits=round(N/200), shuffle=True)` with `groups=article_id`. Take the fold whose size is closest to 200; it will be about 190–210 paragraphs, which is reported as is because articles are not split.
4. **Save** `data/splits/{dataset}_calibration.jsonl` (full items, git-ignored), `data/splits/{dataset}_calibration_ids.txt` (committed, shared with the sibling team), and `results/{dataset}_calibration_distribution.csv` (per-label counts: full split vs sample, as a sanity check).

**Done when:** both files exist, the label shares in the sample are close to the full split, and a rerun with the same seed gives identical IDs.

## 6. Inference (`llm.py`, `parse_output.py`, `run_inference.py`)

### 6.1 Backend: Hugging Face `transformers`

`transformers` is the only backend, locally and on the cluster. Ollama is not used anywhere (it is not documented on the cluster, and it gives no access to the logits needed for the log-probability signal). Existing Ollama code in the repo is replaced by `llm.py`. `transformers` runs locally on CPU (tiny model) and on the cluster GPUs, and it gives direct access to logits. All model-specific code stays inside `llm.py` behind two functions:

```python
load_model(hf_id) -> (model, tokenizer, load_info)       # bf16, device_map="auto"; load_info = load time, memory after load
generate(model, tokenizer, prompt_text, n_samples, seed, max_new_tokens, temperature, top_p)
    -> list of dicts, one per output (n_samples sampled + 1 greedy):
       {"run": 0..4 | "greedy", "text", "token_ids", "decision_logprobs" (filled after parsing),
        "n_input_tokens", "n_output_tokens", "gen_time_s"}
```

- Sampled outputs: **one** `model.generate(do_sample=True, num_return_sequences=n_samples, ...)` call after `torch.manual_seed(seed)`. Greedy: a second call with `do_sample=False`.
- Pass `output_logits=True, return_dict_in_generate=True`. These are the **raw** logits, before temperature/top-p. Immediately compute `log_softmax` per step on the GPU, keep only the log-probs of the `"0"` and `"1"` tokens plus the chosen token for every step, then free the full logits (the Gemma vocabulary is large).
- Use `torch.cuda.synchronize()` around timing on GPU.
- **Mock backend** (`hf_id == "mock"`): returns random but well-formed JSON outputs and random log-probs instantly. It lets the whole pipeline, including `evaluate.py`, be tested without any model.
- **Gemma-3 note:** `google/gemma-3-12b-it` is a multimodal checkpoint. If `AutoModelForCausalLM` fails to load it, use `Gemma3ForConditionalGeneration` in this one place. Gemma is gated on Hugging Face: accept the licence and log in once.
- If the measured throughput (see §8) makes the held-out run too slow, `vllm` can replace the body of these two functions later without changing anything else. Do **not** implement this now.

### 6.2 Parsing and decision log-probabilities (`parse_output.py`)

- `parse(text, n_labels) -> {label_id: {"d": 0|1, "c": 0..100, "d_char_pos": int}}`, using the regex `"(\d+)"\s*:\s*\[\s*([01])\s*,\s*(\d{1,3})\s*\]` (more tolerant than `json.loads` and it gives the character offset of the decision digit). Clip confidence to 0–100. Missing labels are treated as missing, not as negative.
- Map character offset to generated-token index by decoding growing prefixes of the generated ids (simple and robust to multi-byte Polish characters; outputs are short). If the token at that index is a pure `0`/`1` digit, store `lp1`, `lp0`, and `p1 = exp(lp1) / (exp(lp1) + exp(lp0))`; otherwise store NaN and count it.
- Save `parse_ok` (all labels present) and `n_labels_parsed` per output.
- Write a small `if __name__ == "__main__":` self-test with 4–5 handwritten outputs (clean, extra text around the JSON, missing label, malformed).

### 6.3 Main loop (`run_inference.py`)

```
python run_inference.py --model bielik --dataset all [--limit N] [--prompts ...] [--n-samples K]
```

- For each dataset → for each of the 6 prompts → for each item: build the prompt and `seed = config.seed + stable_hash(item_id) % 1_000_000` (same seed across models and prompts), generate, parse, and append **one JSON line per output** to `outputs/raw/{model}/{dataset}/{prompt_id}.jsonl`.
- **Resume:** at start, read the existing file and skip `item_id`s already complete (all 6 outputs present).
- Record per line: `model, dataset, prompt_id, item_id, run, seed, text, parsed, n_input_tokens, n_output_tokens, gen_time_s`.
- **Measurements → `outputs/raw/{model}/run_info.json`** (merged across resumed jobs): hostname, `SLURM_JOB_ID`, GPU name and count (`torch.cuda.get_device_name`), driver/CUDA version (`nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv`), CPU model, torch/transformers versions, model load time, **peak GPU memory** (`torch.cuda.max_memory_allocated` and `max_memory_reserved`, reset per dataset), **peak CPU RSS** (`resource.getrusage(...).ru_maxrss`), and total wall time per dataset. The first call per model is a warm-up and is timed separately.
- Print progress with `tqdm`: items done, s/item, and a running tokens/s figure.

## 7. Evaluation (`evaluate.py` + `metrics.py`)

```
python evaluate.py --dataset semeval    # reads whatever models are available in outputs/raw/
```

### 7.1 Decision table

Build one long table (pandas): one row per **(model, prompt, item, label)** with:

- `gold` (0/1); the 5 sampled decisions; `majority` (failed samples are excluded; ties go to 0 with consistency 0.5, which is documented); `greedy`; `correct = majority == gold`.
- Signals, each oriented so that higher means "more likely correct":
  - `consistency` = share of valid samples agreeing with the majority.
  - `logprob` = mean over samples of P(majority decision) from `p1`; also `logprob_greedy` from the greedy output.
  - `verbal` = mean over samples of P(majority decision), where one sample's P(label=1) = c/100 if d=1 else 1−c/100.
  - `prompt_entropy` = 1 − normalised entropy of the majority decisions across prompts (same model, item, label). Computed twice: over all 6 prompts (calibration analysis) and over the 3 selected prompts only, which is what the held-out run will have. Thresholds for this signal are fitted on the 3-prompt version.
  - `cross_model` = share of the other available models whose majority (same prompt) agrees. NaN when only one model has been run.
  - `label_prior` = per-label accuracy of the majority decision, estimated by **5-fold cross-fitting over articles** within the calibration set (otherwise it scores on its own data).
  - `random` = uniform random, fixed seed.

### 7.2 Metrics (per dataset × model × prompt, plus pooled over prompts)

| Group | Metrics | Output file |
|---|---|---|
| Annotation quality | macro-F1, micro-F1, per-label F1 for the majority vote and the greedy output; parse-failure rate | `quality.csv`, `per_label_f1.csv` |
| **Primary:** consistency vs correctness | **AUROC of each signal for predicting `correct`**: pooled over labels, per label (when both classes are present), and separately for gold-positive and gold-negative decisions | `auroc.csv`, `auroc_per_label.csv` |
| Selective prediction | AURC (risk = error rate among accepted, coverage = share accepted) | `aurc.csv` |
| Calibration | ECE (10 equal-width bins) for `verbal`, `logprob`, `logprob_greedy` | `ece.csv` |
| Item level | item F1 (= 1 when both sets are empty); item consistency = mean label consistency; Spearman ρ between them | `item_spearman.csv` |
| Uncertainty | 95% CI from 1,000 bootstrap resamples **of articles** for AUROC, AURC, macro-F1 and Spearman | columns `ci_low`, `ci_high` in the files above |
| Routing | for coverage 0, 0.05, …, 1 per signal: accept the top-c decisions, replace the rest with gold; hybrid macro-F1; items needing review (any label deferred), as a count and as a share of all items (conversion to hours is done later in the report); error rate among accepted **positive** vs accepted **negative** predictions | `routing.csv` + `routing_{dataset}_{model}.png` |
| Sampling variability / prompt sensitivity | mean consistency and share of unanimous decisions per prompt; pairwise agreement between the prompts' majority decisions; **label language** (v1 vs v2): Δ macro-F1 and Δ AUROC per type, with paired bootstrap CI | `variability.csv`, `prompt_pairs.csv` |
| Runtime | per model: GPU, load time, total GPU hours, s per (item, prompt), input/output tokens/s, peak GPU memory, peak RAM; plus a clearly labelled **extrapolation** to the full held-out run (1,800 items × **3** prompts × 6 outputs = 32,400 generations per model) | `runtime.csv` |

`metrics.py` holds only pure functions on numpy arrays (`auroc`, `aurc`, `ece`, `risk_coverage`, `routing_curve`, `cluster_bootstrap(fn, df, cluster_col, n, seed)`). Use `sklearn.metrics.roc_auc_score` and `f1_score` and `scipy.stats.spearmanr`. Each function gets a 2–3 line docstring stating the definition used, because the definitions go into the report.

### 7.3 Prompt selection (last step of this phase)

The rule is fixed **before** looking at the results and written into the README:

- Select **one prompt per type** (A, B, C), so the held-out run keeps the three prompt types from the Phase-1 plan. Within each type this is a choice between English (v1) and Polish (v2) label names.
- Within a type, pick the variant with the highest **majority-vote macro-F1, averaged over the 3 models and both datasets** (equal weight per model × dataset). If two are within 0.01, pick the one with the lower parse-failure rate; if still tied, pick v1.
- The same 3 prompts are used for every model and dataset. This keeps results comparable and lets the sibling team use the same prompts.
- **Do not select by AUROC or any other confidence-signal metric.** Choosing prompts by how well consistency predicts correctness would bias the main result in favour of the hypothesis.

`evaluate.py --select-prompts` writes `results/prompt_selection.csv` (all 6 prompts with the scores used) and `prompts/selected.txt` (3 ids, committed). It runs only once all three models have finished both datasets.

The operating point and thresholds for the held-out run are fitted on the calibration outputs of the **3 selected prompts only**, so the calibration data mirror the evaluation setting. Note in the report that the same calibration items are used for both prompt selection and threshold fitting.

All results go to `results/{dataset}/`. These are aggregate numbers only, with no text from the data or the outputs, so they are safe to commit.

## 8. Testing locally, then on the cluster

### 8.1 Local (no GPU needed)

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python parse_output.py                                              # parser self-test
python prepare_data.py --config config.yaml                         # needs data/raw/
python run_inference.py --model mock --dataset all --limit 10       # full pipeline, seconds
python evaluate.py --dataset semeval && python evaluate.py --dataset mipd
python run_inference.py --model tiny --dataset semeval --limit 2 --prompts A_v1,A_v2 --n-samples 2   # real HF path on CPU
```

**Done when:** mock produces all results files and plots without errors, tiny produces outputs with real log-probs (parse failures are expected from a 0.5B model), and a rerun of the same command skips the completed items.

### 8.2 Cluster (Eden, hpc.mini.pw.edu.pl)

What the cluster documentation says: login via `ssh LOGIN_EDEN@eden.mini.pw.edu.pl` (from outside the faculty network: `ssh -J LOGIN_MINI@ssh.mini.pw.edu.pl LOGIN_EDEN@eden.mini.pw.edu.pl`). Eden is the **access host only**, with no computation there. Jobs go through Slurm; students use the `student` partition with `--account=GROUP_NAME` and `--gres=gpu:1`. Home is `/home2/<group>/<login>` (shared with the compute nodes), and `/scratch` is temporary. Nothing documents Python environments, modules, containers, Ollama or compute-node internet access, so the first session checks them:

```bash
sinfo; sfree                          # partitions + free GPUs
python3 --version; module avail 2>&1 | head; which apptainer singularity
srun -p student -A GROUP_NAME --gres=gpu:1 --mem=16G --time=00:20:00 --pty bash
  nvidia-smi                          # GPU type -> pick the torch build
  curl -sI https://huggingface.co | head -1   # internet on compute nodes?
  exit
```

- The `stud-*` teaching nodes have RTX 6000 Blackwell GPUs (96 GB). They need a torch build with CUDA ≥ 12.8. A100 nodes work with any recent build. `slurm/setup_env.sh` creates the venv in `/home2/<group>/<login>/` on the login node and installs torch from the matching index URL.
- `slurm/download_models.py`: run once on the login node with `HF_HOME=/home2/<group>/<login>/hf_cache` (about 75 GB for the three models). Jobs then run with `HF_HUB_OFFLINE=1`, which works whether or not compute nodes have internet. Accept the Gemma licence and run `hf auth login` first.
- Copy the data with `rsync -av -e "ssh -J LOGIN_MINI@ssh.mini.pw.edu.pl" data/raw/ LOGIN_EDEN@eden.mini.pw.edu.pl:~/code/data/raw/`, then `chmod -R go-rwx data/` (SemEval terms).

`slurm/run_model.sh` (one job per model, the three run in parallel):

```bash
#!/usr/bin/env bash
#SBATCH --partition=student
#SBATCH --account=GROUP_NAME
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.log
set -euo pipefail
MODEL=$1; shift
source venv/bin/activate
export HF_HOME=/home2/GROUP_NAME/LOGIN/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python run_inference.py --model "$MODEL" "$@"
```

```bash
mkdir -p slurm_logs
sbatch --job-name=smoke_bielik slurm/run_model.sh bielik --dataset all --limit 3     # first: tiny real run per model
sbatch --job-name=bielik slurm/run_model.sh bielik --dataset all                    # then the full calibration run
sacct -j JOBID --format=JobID,JobName,Elapsed,MaxRSS,AllocTRES%60                   # afterwards: Slurm's own measurements for the report
```

Always pass `--time` (the documentation warns that a job without it gets the queue maximum and may wait behind reservations). If a job hits the limit, resubmit the same command; it resumes. Run `evaluate.py` on the login node only if it is light (it is pandas only); otherwise use a CPU-only `srun`.

**Decision point after the smoke run:** look at `runtime.csv`. The calibration run is 400 items × 6 prompts × 6 outputs = 14,400 generations per model. If the measured s/item puts a model above roughly 24 h, cut `max_new_tokens`, batch several items per call, or switch `llm.py` to vLLM. Report the measured number either way, because the Phase-1 review asked for a compute budget. Note that the held-out run uses 3 prompts, not 6, so its cost per item is half the calibration run's; the reviewer's figure of 118,800 generations assumed 3 prompts for all items.

## 9. Implementation order (for Claude Code)

1. Scaffold the folders, `config.yaml`, `requirements.txt`, `.gitignore` and the README skeleton.
2. `labels.yaml` (official names, Polish translations, definitions, rubric, all marked TODO-review) and the 6 entries of `prompts.yaml` (one text per type; v1 = v2 text).
3. `prepare_data.py`; check the distribution CSVs.
4. `parse_output.py` with its self-test.
5. `llm.py` (mock first, then HF) and `run_inference.py`; local mock and tiny runs.
6. `metrics.py` and `evaluate.py` (including `--select-prompts`) on mock outputs; check every CSV, the routing plot and `prompts/selected.txt`.
7. `slurm/` scripts and the README section "Run on Eden".
8. **The team** runs the smoke job and then the three calibration jobs on the cluster.
9. README "Reproduce one result": exact commands from the raw data to `results/semeval/auroc.csv` for one model and one prompt (`--prompts A_v2`), with the expected runtime.

## 10. Out of scope for this step

Held-out evaluation runs (only `prompts/selected.txt` is produced here), threshold/operating-point selection on calibration data (the routing CSV gives the input for it), the classical baseline, vLLM, and any fine-tuning.
