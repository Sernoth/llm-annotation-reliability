#!/usr/bin/env bash
#SBATCH --partition=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x-%j.log
# One inference job for one model. Submit from the repository root, with your group's account:
#   sbatch --account=<group> --job-name=bielik slurm/run_model.sh bielik --dataset all
# Arguments after the model name are passed to src/run_inference.py. A job killed by the time limit
# is resubmitted with the same command: finished items are skipped.
set -euo pipefail
MODEL=$1; shift
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$HOME/hf_cache} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "job ${SLURM_JOB_ID} on $(hostname), model ${MODEL}, args: $*"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python src/run_inference.py --model "$MODEL" "$@"
