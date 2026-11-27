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
  labels.yaml        label ids, raw dataset keys, EN/PL names, PL definitions, PL rubric
  selected.txt       the 3 prompts selected for the held-out evaluation (written by evaluate.py)
prepare_data.py      load -> remove long texts -> stratified sample -> data/splits/
llm.py               model loading, generation (samples + greedy), decision log-probs; mock backend
parse_output.py      parse model output -> per-label decision/confidence
run_inference.py     main loop, resumable, writes outputs/raw/
metrics.py           pure metric functions
evaluate.py          decision table, signals, metrics, prompt selection -> results/
slurm/               scripts for the Eden cluster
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

## Setup

TODO

## Run locally (no GPU)

TODO

## Run on Eden

TODO

## Prompt selection rule

TODO

## Reproduce one result

TODO

## Authors

- Mikołaj Twardowski
- Aleksandra Idczak
- Kacper Wnęk

## License

Code is licensed under the GNU General Public License v3.0 (see `LICENSE`).
