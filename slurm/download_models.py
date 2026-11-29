"""Download the evaluation models into HF_HOME. Run once on the Eden login node, from the repository root:

    source .venv/bin/activate && hf auth login && python slurm/download_models.py

Bielik and Gemma are gated: accept their licences on huggingface.co first. About 71 GB in total.
HF_HOME defaults to $HOME/hf_cache, the same default slurm/run_model.sh uses (jobs then run offline).
"""
import os

os.environ.setdefault("HF_HOME", os.path.expanduser("~/hf_cache"))  # must be set before importing HF libraries

import yaml
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

print(f"HF_HOME = {os.environ['HF_HOME']}", flush=True)
for name in cfg["eval_models"]:
    hf_id = cfg["models"][name]
    path = snapshot_download(hf_id)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(path) for f in files)
    tokenizer_args = {"fix_mistral_regex": True} if hf_id == "CYFRAGOVPL/PLLuM-12B-instruct-2412" else {}
    AutoTokenizer.from_pretrained(hf_id, local_files_only=True, **tokenizer_args)  # check that it loads offline
    print(f"{name}: {hf_id} -> {path} ({size / 1e9:.1f} GB), tokenizer loads offline", flush=True)
