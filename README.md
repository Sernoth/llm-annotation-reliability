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
├── outputs/             (git-ignored) raw generations, run info, error-analysis exports
├── results/             aggregate CSVs and plots
├── notebooks/           EDA and baseline
└── docs/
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

## Authors

- Mikołaj Twardowski
- Aleksandra Idczak
- Kacper Wnęk
