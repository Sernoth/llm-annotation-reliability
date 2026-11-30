# LLM Annotation Reliability

**Is LLM self-consistency a usable signal for routing annotation work?**

We test whether an LLM's agreement with itself across repeated runs predicts whether its label is correct, on two Polish multi-label tasks (SemEval-2023 Task 3 subtask 3, Polish; MIPD), and whether that signal can route annotation decisions: accept confident model decisions, send the rest to a human.

This README covers the **calibration (validation) phase**: 200 stratified items per dataset, 6 prompts, 3 models. Its last step selects the 3 prompts used in the held-out evaluation. The full design is in [docs/implementation_plan.md](docs/implementation_plan.md).

## Models

| Short name | Hugging Face ID |
|---|---|
| `bielik` | `speakleash/Bielik-11B-v3.0-Instruct` |
| `pllum` | `CYFRAGOVPL/PLLuM-12B-instruct-2412` |
| `gemma` | `google/gemma-3-12b-it` |
| `tiny` | `Qwen/Qwen2.5-0.5B-Instruct` (local CPU tests only) |
| `mock` | no model; random valid outputs (pipeline tests) |

All main runs use Hugging Face `transformers` (bf16 on the cluster GPUs), which gives the decision-token log-probabilities.

## Folder structure

```text
README.md              this file
LICENSE                GNU GPL v3.0
requirements.txt       Python dependencies
config.yaml            all experimental settings (seed, sample size, length limit, decoding, models, paths)
prompts/
  prompts.yaml         the 6 prompt templates (Polish)
  labels.yaml          label ids, raw dataset keys, EN/PL names, EN/PL definitions
  fewshot.yaml         IDs of the few-shot examples per dataset (prompt type C); no text
  selected.txt         the 3 prompts selected for evaluation (written by evaluate.py)
src/                   all code; run every script from the repository root
  prepare_data.py      load -> remove few-shot articles and long texts -> stratified sample -> data/splits/
  llm.py               model loading, generation (samples + greedy), decision log-probs; mock backend
  parse_output.py      parse model output -> per-label decision/confidence
  run_inference.py     main loop, resumable, writes outputs/raw/ (the only part that needs a GPU)
  metrics.py           pure metric functions
  evaluate.py          decision table, signals, metrics, prompt selection -> results/ (CPU)
  llm_local.py, run_inference_local.py
                       supplementary local run through Ollama (quantised; config_local.yaml,
                       run_models_local.sh); not part of the main pipeline, no log-probs
slurm/                 scripts for the Eden cluster
notebooks/eda.ipynb    exploratory data analysis
docs/                  implementation plan
data/raw/              [git-ignored] datasets as obtained
data/splits/           *_calibration.jsonl [git-ignored, contains text]; *_calibration_ids.txt [committed]
outputs/               [private] raw generations, run_info.json, error-analysis exports
results/               [committed] aggregate CSVs and plots only
```

## Data

The raw datasets are not distributed with this repository:

- **SemEval-2023 Task 3 (Polish)** [restricted]: from the task organisers; redistribution is prohibited. Place `train-labels-subtask-3.txt` and `train-labels-subtask-3.template` in `data/raw/SemEval23/`.
- **MIPD** [CC BY-NC-ND 4.0]: from github.com/ArkadiusDS/MIPD. Place `train.csv`, `validation.csv`, `test.csv` in `data/raw/MIPD/`.

### Item IDs

The shared ID files (`data/splits/*_ids.txt`, `prompts/fewshot.yaml`) identify items as follows:

- **SemEval:** `{article_id}_{paragraph_no}`, from the first two columns of `train-labels-subtask-3.txt` (e.g. `2542_15`). In the train `.template` file, 16 paragraphs are not on their own line: an article's last paragraph is joined to the next article's first paragraph, with the next article's ID stuck to the end of the text (e.g. `…Obronności Kraju.25131<TAB>1<TAB><title>`). `prepare_data.py` splits these back into two paragraphs.
- **MIPD:** the dataset has no ID column, so IDs are `mipd_{split}_{row:05d}`, where `row` is the 0-based row position in `{split}.csv` excluding the header (e.g. `mipd_train_01977` is the 1,978th article of `train.csv`).
  **These IDs are valid only for the unmodified MIPD CSV files in their original row order.** Re-sorting, filtering or a different release silently changes which article an ID points to.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login        # Bielik and Gemma are gated: accept their licences on huggingface.co first
```

Tested with Python 3.12. Versions are pinned in `requirements.txt` except torch (CPU build locally; `slurm/setup_env.sh` installs a CUDA build on Eden).

## Run locally (CPU, no real model)

```bash
python src/parse_output.py     # parser self-test
python src/prepare_data.py     # calibration samples -> data/splits/ (~15 s; downloads the three tokenizers)
python src/run_inference.py --model mock --dataset all --limit 10      # whole pipeline, seconds
python src/run_inference.py --model tiny --dataset semeval --limit 2 --prompts A_v1,A_v2 --n-samples 2   # real HF path, ~2 min
```

`prepare_data.py` is deterministic: rerunning it gives the same `*_calibration_ids.txt`. `run_inference.py` skips items that already have all outputs, so an interrupted command can simply be repeated.

To try `evaluate.py` on mock outputs, use a copy of `config.yaml` with `results_dir` and `selected_prompts_file` pointing outside the repository, so mock numbers are never committed:

```bash
python src/evaluate.py --config /tmp/config_mock.yaml --models mock
```

## Run on Eden

Only inference runs on the cluster; evaluation runs locally on the copied outputs. Placeholders: `<login_mini>`, `<login_eden>`, `<group>`, `<repo-url>`.

**0. Check the cluster** (first session only; Eden is the access host, nothing is computed there):

```bash
ssh -J <login_mini>@ssh.mini.pw.edu.pl <login_eden>@eden.mini.pw.edu.pl
sinfo; sfree                                   # partitions and free GPUs
python3 --version; module avail 2>&1 | head    # need Python >= 3.11
srun -p student -A <group> --gres=gpu:1 --mem=16G --time=00:20:00 --pty bash
  nvidia-smi                                   # RTX 6000 Blackwell needs a CUDA >= 12.8 torch build
  exit
```

**1. Code and environment** (login node; push your local commits first):

```bash
git clone <repo-url> && cd llm-annotation-reliability
bash slurm/setup_env.sh        # creates .venv; options: PYTHON=python3.12 TORCH_CUDA=cu130
```

**2. Models** (login node, once, ~71 GB into `~/hf_cache`; jobs then run offline):

```bash
source .venv/bin/activate && hf auth login && python slurm/download_models.py
```

**3. Data** (from your machine; `data/raw/` and `data/splits/*.jsonl` are git-ignored and must stay private):

```bash
rsync -av -e "ssh -J <login_mini>@ssh.mini.pw.edu.pl" data/raw data/splits \
      <login_eden>@eden.mini.pw.edu.pl:llm-annotation-reliability/data/
ssh -J <login_mini>@ssh.mini.pw.edu.pl <login_eden>@eden.mini.pw.edu.pl "chmod -R go-rwx llm-annotation-reliability/data"
```

**4. Smoke job** (3 items per dataset, all 6 prompts, per model):

```bash
mkdir -p slurm_logs
for m in bielik pllum gemma; do
  sbatch --account=<group> --job-name=smoke_$m --time=01:00:00 slurm/run_model.sh $m --dataset all --limit 3
done
squeue --me                                  # logs: slurm_logs/<job-name>-<job-id>.log
python slurm/smoke_report.py bielik          # parse rate, truncation, s/item, EXTRAPOLATED full-run hours
```

If a model's extrapolated full run exceeds ~24 h, or many outputs are truncated, discuss before the full run (options: lower `max_new_tokens_per_label`, batch items, vLLM). The full run reuses the smoke outputs (same items, same seeds).

**5. Full calibration run** (400 items × 6 prompts × 6 outputs = 14,400 generations per model; jobs run in parallel):

```bash
for m in bielik pllum gemma; do
  sbatch --account=<group> --job-name=$m slurm/run_model.sh $m --dataset all
done
```

If a job hits the 24 h limit, submit the same command again; it resumes. Failed items are listed in `outputs/raw/<model>/failures.jsonl` and retried on the next submission. Measurements are in `outputs/raw/<model>/run_info.json`; Slurm's own figures: `sacct -j <job-id> --format=JobID,JobName,Elapsed,MaxRSS,AllocTRES%60`.

**6. Copy the outputs back** (from your machine):

```bash
rsync -av -e "ssh -J <login_mini>@ssh.mini.pw.edu.pl" \
      <login_eden>@eden.mini.pw.edu.pl:llm-annotation-reliability/outputs/raw/ outputs/raw/
```

**7. Evaluate locally:**

```bash
python src/evaluate.py --select-prompts    # all 3 models, both datasets -> results/prompt_selection.csv, prompts/selected.txt
python src/evaluate.py --dataset all       # ~12 min (mostly bootstrap) -> results/{semeval,mipd}/
```

Run the selection first: the evaluation then adds the cross-prompt agreement signal and the routing plots for the selected prompts. The error-analysis export (with text) goes to the private `outputs/errors/`.

## Prompt selection rule

Fixed before any results were seen (implementation plan §7.3):

- One prompt per type (A, B, C); within a type, choose between English (v1) and Polish (v2) label names and definitions.
- Pick the variant with the higher **majority-vote macro-F1, averaged over the 3 models and both datasets** (equal weight per model × dataset).
- If within 0.01, pick the one with the lower parse-failure rate; if still tied, pick v1.
- The same 3 prompts are used for every model and dataset.
- Never select by AUROC or any other confidence-signal metric, which would bias the main result towards the hypothesis.

## Reproduce one result

TODO (implementation step 9, after the calibration runs): exact commands from the raw data to `results/semeval/auroc.csv` for one model and one prompt (`--prompts A_v2`), with the measured runtime.

## Authors

- Mikołaj Twardowski
- Aleksandra Idczak
- Kacper Wnęk

## License

Code is licensed under the GNU General Public License v3.0 (see `LICENSE`).
