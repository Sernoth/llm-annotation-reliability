# LLM Annotation Reliability

**Is LLM self-consistency a usable signal for routing annotation work?**

We test whether the agreement of an LLM with itself across repeated runs predicts whether its label is correct, on two Polish multi-label tasks (SemEval-2023 Task 3 subtask 3, Polish; MIPD), and whether that signal can route annotation decisions: accept confident model decisions, send the rest to a human.

This README covers the **calibration (validation) phase**: 200 stratified items per dataset, 6 prompts, 3 models. Its last step selects the 3 prompts used in the held-out evaluation. The full design is in [docs/implementation_plan.md](docs/implementation_plan.md).

## Folder structure

```text
README.md            this file
LICENSE              GNU GPL v3.0
requirements.txt     Python dependencies
config.yaml          ALL experimental settings (seed, sample size, length limit, decoding, models, paths)
prompts/
  prompts.yaml       the 6 prompt templates (Polish)
  labels.yaml        label ids, raw dataset keys, EN/PL names, EN/PL definitions
  fewshot.yaml       IDs of the few-shot examples per dataset (prompt type C); no text
  selected.txt       the 3 prompts selected for the held-out evaluation (written by evaluate.py)
src/                 all code; run every script from the repository root (python src/<script>.py)
  prepare_data.py    load -> remove few-shot articles and long texts -> stratified sample -> data/splits/
  llm.py             model loading, generation (samples + greedy), decision log-probs; mock backend
  parse_output.py    parse model output -> per-label decision/confidence
  run_inference.py   main loop, resumable, writes outputs/raw/ (the only part that needs a GPU)
  metrics.py         pure metric functions
  evaluate.py        decision table, signals, metrics, prompt selection -> results/ (runs locally, CPU)
slurm/               scripts for the Eden cluster
notebooks/           exploratory analysis (eda.ipynb)
data/raw/            [git-ignored] datasets as obtained
data/splits/         *_calibration.jsonl [git-ignored, contains text], *_calibration_ids.txt [committed]
outputs/             [git-ignored, private] raw generations, run_info.json, error-analysis exports
results/             [committed] aggregate CSVs and plots only
docs/                implementation plan
```

## Data

Raw datasets are not distributed in this repository:

- **SemEval-2023 Task 3 (Polish)** [RESTRICTED]: distributed by the task organisers under terms that prohibit redistribution. Place `train-labels-subtask-3.txt` and `train-labels-subtask-3.template` in `data/raw/SemEval23/`.
- **MIPD** [CC BY-NC-ND 4.0]: from github.com/ArkadiusDS/MIPD. Place `train.csv`, `validation.csv`, `test.csv` in `data/raw/MIPD/`.

### Item IDs

The shared ID files (`data/splits/*_ids.txt`, `prompts/fewshot.yaml`) identify items as follows:

- **SemEval:** `{article_id}_{paragraph_no}`, taken from the first two columns of `train-labels-subtask-3.txt` (e.g. `2542_15`). In the train `.template` file, 16 paragraphs are not on their own line. The article's last paragraph and the next article's first paragraph (usually its title, paragraph 1) are joined, and the next article's ID is stuck to the end of the text (e.g. `…Obronności Kraju.25131<TAB>1<TAB><title>`). `prepare_data.py` splits these lines back into two paragraphs.
- **MIPD:** the dataset has no ID column, so IDs are constructed as `mipd_{split}_{row:05d}`, where `row` is the 0-based position of the row in `{split}.csv`, not counting the header (e.g. `mipd_train_01977` is the 1,978th article of `train.csv`). In the files used here, no text contains a line break and no article is duplicated within a split, so `row` equals the file line number minus 2.
  **These IDs are only valid for the unmodified MIPD CSV files in their original row order** (github.com/ArkadiusDS/MIPD). Re-sorting, filtering or a different release changes which article an ID points to, without any error.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login        # Bielik and Gemma are gated: accept their licences on huggingface.co first
```

Tested with Python 3.12. Versions are pinned in `requirements.txt`, except torch (CPU build locally; on Eden `slurm/setup_env.sh` installs a CUDA build). All settings are in `config.yaml`; all prompt texts and labels are in `prompts/`. Run every command from the repository root.

## Run locally (no GPU)

```bash
python src/parse_output.py     # parser self-test
python src/prepare_data.py     # calibration samples -> data/splits/ (~15 s; downloads the three tokenizers)
python src/run_inference.py --model mock --dataset all --limit 10     # whole pipeline without a model, seconds
python src/run_inference.py --model tiny --dataset semeval --limit 2 --prompts A_v1,A_v2 --n-samples 2   # real HF path on CPU, ~2 min
```

`prepare_data.py` is deterministic (fixed seed): rerunning it gives the same `*_calibration_ids.txt`. `run_inference.py` skips items that already have all outputs, so the same command can be repeated after an interruption.

`evaluate.py` writes to `results_dir` and `selected_prompts_file` from the config. To try it on mock outputs, use a copy of `config.yaml` with both pointing outside the repository, so mock numbers are never committed:
`python src/evaluate.py --config /tmp/config_mock.yaml --models mock`.

## Run on Eden

Only inference (`run_inference.py`) runs on the cluster. Evaluation runs locally on the copied outputs (CPU only, see the last step). Placeholders: `<login_mini>`, `<login_eden>`, `<group>`, `<repo-url>`.

**0. First session: check the cluster** (Eden is the access host only; nothing is computed there).

```bash
ssh -J <login_mini>@ssh.mini.pw.edu.pl <login_eden>@eden.mini.pw.edu.pl
sinfo; sfree                                   # partitions and free GPUs
python3 --version; module avail 2>&1 | head    # need Python >= 3.11
srun -p student -A <group> --gres=gpu:1 --mem=16G --time=00:20:00 --pty bash
  nvidia-smi                                   # GPU type (RTX 6000 Blackwell needs a CUDA >= 12.8 torch build)
  curl -sI https://huggingface.co | head -1    # internet on compute nodes? (not required: jobs run offline)
  exit
```

**1. Code and environment** (login node). Push your local commits first.

```bash
git clone <repo-url> && cd llm-annotation-reliability
bash slurm/setup_env.sh        # creates .venv; options: PYTHON=python3.12 TORCH_CUDA=cu130
```

**2. Models** (login node, once, ~71 GB into `~/hf_cache`):

```bash
source .venv/bin/activate && hf auth login && python slurm/download_models.py
```

**3. Data** (from your machine). `data/raw/` and `data/splits/*.jsonl` are git-ignored, so copy them; the SemEval terms require the files to be private:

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
python slurm/smoke_report.py bielik          # after the job: parse rate, truncation, s per item, EXTRAPOLATED full-run hours
```

Decision point: if a model's extrapolated full run is above ~24 h, or many outputs are truncated, discuss before the full run (options: lower `max_new_tokens_per_label`, batch items, or vLLM). The smoke outputs are kept: the full run reuses them (same items, same seeds).

**5. Full calibration run** (400 items x 6 prompts x 6 outputs = 14,400 generations per model; the three jobs run in parallel):

```bash
for m in bielik pllum gemma; do
  sbatch --account=<group> --job-name=$m slurm/run_model.sh $m --dataset all
done
```

If a job hits the 24 h limit, submit the same command again; it continues where it stopped. Items that failed to generate (e.g. out of memory) are listed in `outputs/raw/<model>/failures.jsonl` and retried on the next submission. Measurements are in `outputs/raw/<model>/run_info.json`; Slurm's own figures for the report: `sacct -j <job-id> --format=JobID,JobName,Elapsed,MaxRSS,AllocTRES%60`.

**6. Copy the outputs back** (from your machine; they stay private in the git-ignored `outputs/`):

```bash
rsync -av -e "ssh -J <login_mini>@ssh.mini.pw.edu.pl" \
      <login_eden>@eden.mini.pw.edu.pl:llm-annotation-reliability/outputs/raw/ outputs/raw/
```

**7. Evaluate locally:**

```bash
python src/evaluate.py --select-prompts    # needs all 3 models on both datasets -> results/prompt_selection.csv, prompts/selected.txt
python src/evaluate.py --dataset all       # ~12 min, mostly the 1,000 bootstrap resamples -> results/{semeval,mipd}/
```

Run the selection first: the evaluation then adds the 3-prompt agreement signal and draws the routing plots for the selected prompts. The error-analysis export (with text) goes to the private `outputs/errors/`.

## Prompt selection rule

Fixed before any results were seen (implementation plan §7.3):

- One prompt per type (A, B, C); within a type the choice is between English (v1) and Polish (v2) label names and definitions.
- Pick the variant with the higher **majority-vote macro-F1, averaged over the 3 models and both datasets** (equal weight per model x dataset).
- If the two are within 0.01, pick the one with the lower parse-failure rate; if still tied, pick v1.
- The same 3 prompts are used for every model and dataset.
- Never select by AUROC or any other confidence-signal metric: that would bias the main result in favour of the hypothesis.

The same calibration items are used for prompt selection and, later, for fitting thresholds.

## Reproduce one result

TODO (implementation step 9, after the calibration runs): exact commands from the raw data to `results/semeval/auroc.csv` for one model and one prompt (`--prompts A_v2`), with the measured runtime.

## Authors

- Mikołaj Twardowski
- Aleksandra Idczak
- Kacper Wnęk

## License

Code is licensed under the GNU General Public License v3.0 (see `LICENSE`).
