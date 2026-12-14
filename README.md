# LLM Annotation Reliability

**Is LLM self-consistency a usable signal for routing annotation work?**

We test whether an LLM's agreement with itself across repeated runs predicts whether its label is correct, on two Polish multi-label tasks (SemEval-2023 Task 3 subtask 3, Polish and MIPD), and whether that signal can route annotation decisions: accept confident model decisions, send the rest to a human.

This README covers the **calibration (validation) phase**: 200 stratified items per dataset, 6 prompts, 3 models. Its last step selects the 3 prompts used in the evaluation.

| Short name | Hugging Face ID |
|---|---|
| bielik | `speakleash/Bielik-11B-v3.0-Instruct` |
| pllum | `CYFRAGOVPL/PLLuM-12B-instruct-2412` |
| gemma | `google/gemma-3-12b-it` |

All runs use Hugging Face `transformers` (bf16 on GPU), which gives the decision-token log-probabilities. All settings (seed, sample size, length limit, decoding, paths) are in `config.yaml`.

## Folder structure

```text
├── config.yaml          all experimental settings
├── requirements.txt
├── src/
│   ├── prepare_data.py  load → drop few-shot articles and long texts → stratified sample → data/splits/
│   ├── llm.py           model loading, generation (5 samples + greedy), decision-token log-probs
│   ├── parse_output.py  model output → per-label decision and confidence
│   ├── run_inference.py main loop → outputs/raw/ (needs GPU)
│   ├── metrics.py       metric functions
│   └── evaluate.py      decision table, signals, metrics, prompt selection → results/
├── prompts/
│   ├── prompts.yaml     6 prompt templates: A/B/C in v1 (EN labels) and v2 (PL labels)
│   ├── labels.yaml      label ids, raw dataset keys, EN/PL names and definitions
│   └── fewshot.yaml     IDs of the few-shot examples
├── slurm/               Eden: setup_env.sh, download_models.py, run_model.sh
├── data/
│   ├── raw/             (git-ignored) datasets as obtained
│   └── splits/          *_ids.txt committed; *.jsonl git-ignored (contain text)
├── outputs/             raw generations, run info, error-analysis exports (git-ignored, except the
│                        MIPD raw outputs outputs/raw/<model>/mipd/ and outputs/raw/<model>/run_info.json)
├── results/             aggregate CSVs and plots
└── notebooks/           EDA and baseline
```
## Data

Data is not distributed with this repository, you have to obtain it yourself:

- **SemEval-2023 Task 3, Polish** (restricted, register [here](https://propaganda.math.unipd.it/semeval2023task3/index.html) to obtain it): put `train-labels-subtask-3.txt`, `train-labels-subtask-3.template`, `dev-labels-subtask-3.txt`, `dev-labels-subtask-3.template` in `data/raw/SemEval23/`.
- **MIPD** (CC BY-NC-ND 4.0, [github.com/ArkadiusDS/MIPD](https://github.com/ArkadiusDS/MIPD)): put `train.csv`, `validation.csv`, `test.csv` in `data/raw/MIPD/`.

### Item IDs

The shared ID files (`data/splits/*_ids.txt`, `prompts/fewshot.yaml`) identify items as follows:

- **SemEval:** `{article_id}_{paragraph_no}`, from the first two columns of `train-labels-subtask-3.txt` (e.g. `2542_15`). In the train `.template` file, 16 paragraphs are not on their own line (an article's last paragraph is joined to the next article's first, with the next article's ID stuck to the end of the text); `prepare_data.py` splits them back.
- **MIPD:** `mipd_{split}_{row:05d}`, where `row` is the 0-based row position in `{split}.csv` excluding the header (e.g. `mipd_train_01977`). **Valid only for the unmodified MIPD CSV files in their original row order.**


## Setup

We use Python 3.12, and package versions are pinned in `requirements.txt`, except torch (CPU build locally, `slurm/setup_env.sh` installs a CUDA build on Eden).

```bash
git clone <repo-url>
cd llm-annotation-reliability
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf auth login        # Bielik and Gemma are gated: accept their licences on Hugging Face first
```

## Small example run

Runs one real model (Bielik) locally on CPU, with one prompt and 2 items per dataset, to check that the whole pipeline works end to end. On CPU the model is loaded in float32, which needs about 50 GB of RAM.

```bash
python src/parse_output.py     # parser self-test
python src/prepare_data.py     # calibration samples -> data/splits/ (~15 s; downloads the three tokenizers)
python src/run_inference.py --model bielik --dataset all --limit 2 --prompts A_v1
head -c 2000 outputs/raw/bielik/semeval/A_v1.jsonl   # raw output 
```

Each item gets 6 generations (5 sampled + 1 greedy).

To run `evaluate.py` on these few items, use a copy of `config.yaml` whose `results_dir` and `selected_prompts_file` point outside the repository, so the example numbers are never committed:

```bash
python src/evaluate.py --config /tmp/config_example.yaml --models bielik
```

## Reproduce all results (Eden cluster)

Inference runs on Eden, evaluation runs locally on the copied outputs.

**1. Environment, data and models** (on Eden):

```bash
git clone <repo-url>
cd llm-annotation-reliability
bash slurm/setup_env.sh               # creates .venv with CUDA torch
# copy data/raw/ from your machine (it is not in git), then:
source .venv/bin/activate
hf auth login
python slurm/download_models.py       # pre-downloads the three models
python src/prepare_data.py            # writes data/splits/*.jsonl (git-ignored)
mkdir -p slurm_logs
```

**2. Full calibration run** (400 items × 6 prompts × 6 outputs = 14,400 generations per model):

```bash
for m in bielik pllum gemma; do
  sbatch --account=<group> --job-name=$m slurm/run_model.sh $m --dataset all
done
```

Runs are resumable: if a job hits the 24 h limit, submit the same command again. Failed items are listed in `outputs/raw/<model>/failures.jsonl` and retried on the next submission. Measured runtime and memory are in `outputs/raw/<model>/run_info.json`; Slurm's figures: `sacct -j <job-id> --format=JobID,JobName,Elapsed,MaxRSS,AllocTRES%60`.

**3. Copy the outputs back to your machine** (on your machine):

```bash
rsync -av -e "ssh -J <login_mini>@ssh.mini.pw.edu.pl" <login_eden>@eden.mini.pw.edu.pl:llm-annotation-reliability/outputs/raw/ outputs/raw/
```

**4. Evaluate** (on your machine):

```bash
python src/evaluate.py --select-prompts 
python src/evaluate.py --dataset all
```

Run the selection first: the evaluation then adds the cross-prompt agreement signal and the routing plots for the selected prompts. The error-analysis export (contains text) goes to the private `outputs/errors/`.

## Reproduce the MIPD results only (Eden cluster)

SemEval-PL is restricted, so this is the reproduction anyone can run: it uses only the public MIPD data (`--dataset mipd` at every step). Our MIPD raw outputs (`outputs/raw/<model>/mipd/`, model answers and metadata only, no prompt or article text) and `run_info.json` are committed, so a re-run can be compared with them. The re-run writes to `outputs_rerun/` and `results_rerun/` (git-ignored); otherwise `run_inference.py` would find our committed outputs and skip every item.

**1. Environment, data and sample** (on Eden; only `data/raw/MIPD/` is needed):

```bash
git clone <repo-url>
cd llm-annotation-reliability
bash slurm/setup_env.sh
source .venv/bin/activate
hf auth login
python slurm/download_models.py
mkdir -p outputs_rerun slurm_logs
sed -e 's#^outputs_dir:.*#outputs_dir: outputs_rerun#' -e 's#^results_dir:.*#results_dir: results_rerun#' \
    config.yaml > outputs_rerun/config.yaml
python src/prepare_data.py --config outputs_rerun/config.yaml --dataset mipd
git diff --exit-code data/splits/mipd_calibration_ids.txt   # no output = same 200 MIPD validation items as ours
```

**2. Inference** (200 items × 6 prompts × 6 outputs = 7,200 generations per model):

```bash
for m in bielik pllum gemma; do
  sbatch --account=<group> --job-name=$m slurm/run_model.sh $m --config outputs_rerun/config.yaml --dataset mipd
done
```

Our measured wall time on one RTX PRO 6000 Blackwell (`outputs/raw/<model>/run_info.json`): Bielik 2.5 h, PLLuM 2.5 h, Gemma 4.8 h.

**3. Copy back and evaluate** (on your machine):

```bash
rsync -av -e "ssh -J <login_mini>@ssh.mini.pw.edu.pl" <login_eden>@eden.mini.pw.edu.pl:llm-annotation-reliability/outputs_rerun/ outputs_rerun/
python src/evaluate.py --config outputs_rerun/config.yaml --dataset mipd
```

Do not run `--select-prompts` here: prompt selection averages over both datasets and needs SemEval outputs. The evaluation uses the committed selection in `prompts/selected.txt` (`A_v1`, `B_v2`, `C_v2`).

**4. Compare with our results.** The reference outputs are `results/mipd/quality.csv` (macro-F1 per model × prompt) and `results/mipd/auroc.csv` (AUROC per signal; rows with `subset` = `all`), both from the MIPD validation calibration sample. Compare the same files in `results_rerun/mipd/` with them. Our raw MIPD outputs, for comparing individual generations, are in `outputs/raw/<model>/mipd/<prompt_id>.jsonl` (one line per item and run, matched by `item_id` and `run`); yours are at the same paths under `outputs_rerun/raw/`.

Expected values for the selected prompts (95% article-clustered bootstrap CIs in brackets):

| Model | Prompt | Macro-F1 | AUROC, self-consistency | AUROC, decision-token log-prob |
|---|---|---|---|---|
| bielik | A_v1 | 0.150 [0.111, 0.185] | 0.597 [0.573, 0.621] | 0.729 [0.694, 0.761] |
| bielik | B_v2 | 0.181 [0.137, 0.223] | 0.614 [0.578, 0.650] | 0.731 [0.687, 0.771] |
| bielik | C_v2 | 0.129 [0.079, 0.175] | 0.653 [0.621, 0.683] | 0.845 [0.816, 0.874] |
| pllum | A_v1 | 0.135 [0.079, 0.188] | 0.727 [0.698, 0.757] | 0.836 [0.812, 0.861] |
| pllum | B_v2 | 0.139 [0.073, 0.201] | 0.759 [0.728, 0.791] | 0.867 [0.838, 0.896] |
| pllum | C_v2 | 0.048 [0.000, 0.111] | 0.704 [0.670, 0.741] | 0.784 [0.741, 0.822] |
| gemma | A_v1 | 0.091 [0.061, 0.121] | 0.512 [0.501, 0.522] | 0.523 [0.491, 0.554] |
| gemma | B_v2 | 0.115 [0.075, 0.155] | 0.520 [0.508, 0.533] | 0.562 [0.531, 0.595] |
| gemma | C_v2 | 0.150 [0.095, 0.200] | 0.552 [0.533, 0.572] | 0.668 [0.635, 0.702] |

`evaluate.py` is deterministic: run on our committed outputs (`python src/evaluate.py --dataset mipd`) it gives exactly these values. Seeds are fixed, but sampled GPU generation can differ with the GPU model and the CUDA, torch and transformers versions (ours are in `run_info.json`), so a re-run should fall inside the CIs rather than match every digit.

## Reproduce the MIPD results locally on CPU (no NVIDIA GPU)

The full MIPD run can also be done on a machine without CUDA. This is not realistic in practice and generations take far longer than on a GPU. We have not measured a full CPU run. 

```bash
# setup as in "Setup" above, with data/raw/MIPD/ in place
mkdir -p outputs_rerun
sed -e 's#^outputs_dir:.*#outputs_dir: outputs_rerun#' -e 's#^results_dir:.*#results_dir: results_rerun#' \
    config.yaml > outputs_rerun/config.yaml
python src/prepare_data.py --config outputs_rerun/config.yaml --dataset mipd
git diff --exit-code data/splits/mipd_calibration_ids.txt   # no output = same 200 MIPD validation items as ours
for m in bielik pllum gemma; do
  python src/run_inference.py --config outputs_rerun/config.yaml --model $m --dataset mipd   # resumable
done
python src/evaluate.py --config outputs_rerun/config.yaml --dataset mipd
```

Compare `results_rerun/mipd/quality.csv` and `results_rerun/mipd/auroc.csv` with the table above, and individual generations in `outputs_rerun/raw/<model>/mipd/<prompt_id>.jsonl` with ours in `outputs/raw/<model>/mipd/<prompt_id>.jsonl`. Expect differences within the CIs: float32 on CPU is a different numeric setting from our bf16 GPU run, so the sampled outputs will not be identical.

## Authors

- Mikołaj Twardowski
- Aleksandra Idczak
- Kacper Wnęk
