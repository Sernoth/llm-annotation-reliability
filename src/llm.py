"""Model backend: loading, generation (n sampled + 1 greedy), decision-token log-probs, measurements.

All model-specific code lives here. Backends:
  - Hugging Face transformers (bf16 on GPU, float32 on CPU)
  - mock (hf_id == "mock"): random but well-formed outputs, no model; tests the whole pipeline.
"""
import hashlib
import math
import os
import platform
import random
import resource
import sys
import time

# Keep local inference on the same cache used by slurm/download_models.py.
# Respect an explicit HF_HOME (for example, a cluster-specific cache path).
os.environ.setdefault("HF_HOME", os.path.expanduser("~/hf_cache"))

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def load_model(hf_id):
    """Return (model, tokenizer, load_info). For the mock backend model and tokenizer are None."""
    t0 = time.perf_counter()
    if hf_id == "mock":
        return None, None, {"load_time_s": 0.0, "device": "none", "dtype": "none"}
    cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if cuda else torch.float32
    tokenizer_args = {"fix_mistral_regex": True} if hf_id == "CYFRAGOVPL/PLLuM-12B-instruct-2412" else {}
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **tokenizer_args)
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, device_map="auto" if cuda else "cpu")
    except ValueError:
        # google/gemma-3-12b-it is a multimodal checkpoint; text-only use goes through this class.
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(hf_id, dtype=dtype, device_map="auto" if cuda else "cpu")
    model.eval()
    # Drop the checkpoint's own sampling defaults (e.g. Gemma ships top_k=64), so every model decodes
    # with exactly the settings passed in generate(). Only the special-token ids are kept.
    g = model.generation_config
    eos = g.eos_token_id if g.eos_token_id is not None else tokenizer.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    pad = g.pad_token_id if g.pad_token_id is not None else tokenizer.pad_token_id
    model.generation_config = GenerationConfig(bos_token_id=g.bos_token_id, eos_token_id=eos,
                                               pad_token_id=pad if pad is not None else eos[0])
    _sync()
    info = {"load_time_s": round(time.perf_counter() - t0, 2), "device": str(model.device), "dtype": str(dtype)}
    if cuda:
        info["gpu_mem_allocated_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    return model, tokenizer, info


def make_decode(tokenizer):
    """decode(ids) -> text. The mock backend uses one 'token' per character."""
    if tokenizer is None:
        return lambda ids: "".join(map(chr, ids))
    return lambda ids: tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def generate(model, tokenizer, prompt_text, n_samples, seed, max_new_tokens, temperature, top_p, n_labels):
    """Return n_samples sampled outputs (run 0..n-1) and 1 greedy output (run "greedy").

    Each output: {"run", "text", "token_ids", "step_lp01", "n_input_tokens", "n_output_tokens",
    "truncated", "gen_time_s"}. step_lp01[t] = (log P("0"), log P("1")) at step t from the RAW logits
    (before temperature/top-p). The n sampled outputs come from one generate() call, so their
    gen_time_s is the time of that whole call. n_labels is used only by the mock backend.
    """
    if model is None:
        return _mock_generate(prompt_text, n_samples, seed, n_labels)
    messages = [{"role": "user", "content": prompt_text}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(model.device)
    digit_ids = tokenizer.convert_tokens_to_ids(["0", "1"])
    eos = set(model.generation_config.eos_token_id)
    common = dict(max_new_tokens=max_new_tokens, top_k=0, repetition_penalty=1.0,
                  output_logits=True, return_dict_in_generate=True)
    outputs = []
    for run_kind in ["sampled", "greedy"]:
        if run_kind == "sampled":
            torch.manual_seed(seed)
            kwargs = dict(do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=n_samples)
        else:
            kwargs = dict(do_sample=False, num_return_sequences=1)
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, **common, **kwargs)
        _sync()
        call_time = time.perf_counter() - t0
        # Keep only log P("0") and log P("1") per step, then free the full logits (large vocabularies).
        lp01 = torch.stack([torch.log_softmax(step.float(), dim=-1)[:, digit_ids] for step in out.logits], dim=1).cpu()
        del out.logits
        n_in = inputs["input_ids"].shape[1]
        for i in range(out.sequences.shape[0]):
            ids = out.sequences[i, n_in:].tolist()
            end = next((t for t, x in enumerate(ids) if x in eos), None)
            truncated = end is None
            ids = ids if truncated else ids[:end]
            outputs.append({"run": i if run_kind == "sampled" else "greedy",
                            "text": make_decode(tokenizer)(ids), "token_ids": ids,
                            "step_lp01": lp01[i, : len(ids)].tolist(),
                            "n_input_tokens": n_in, "n_output_tokens": len(ids), "truncated": truncated,
                            "gen_time_s": round(call_time, 3)})
    return outputs


def _mock_generate(prompt_text, n_samples, seed, n_labels):
    """Random well-formed outputs. Per (item, prompt, label) a latent P(1) makes the samples agree
    to a varying degree; about 5% of outputs drop one label, to exercise the missing-label path."""
    rng = random.Random(f"{seed}-{hashlib.sha256(prompt_text.encode()).hexdigest()}")
    p_label = {k: rng.betavariate(0.5, 0.5) for k in range(1, n_labels + 1)}
    outputs = []
    for run in list(range(n_samples)) + ["greedy"]:
        dropped = rng.randint(1, n_labels) if run != "greedy" and rng.random() < 0.05 else None
        pairs = []
        for k, p in p_label.items():
            d = int(p > 0.5) if run == "greedy" else int(rng.random() < p)
            if k != dropped:
                pairs.append(f'"{k}": [{d}, {rng.randint(50, 100)}]')
        text = "{" + ", ".join(pairs) + "}"
        ids = [ord(ch) for ch in text]
        lp01 = []
        for _ in ids:
            p1 = min(max(rng.random(), 1e-6), 1 - 1e-6)
            lp01.append((math.log(1 - p1), math.log(p1)))
        outputs.append({"run": run, "text": text, "token_ids": ids, "step_lp01": lp01,
                        "n_input_tokens": len(prompt_text.split()), "n_output_tokens": len(ids),
                        "truncated": False, "gen_time_s": 0.0})
    return outputs


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def hardware_info():
    """Machine and software facts, recorded once per job (the driver version is in the Slurm log)."""
    info = {"node": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "cpu": platform.processor(),
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    if torch.cuda.is_available():
        info |= {"gpu_name": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
                 "cuda_version": torch.version.cuda}
    return info


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def memory_stats():
    """Peak GPU memory since the last reset and peak CPU RSS of the process (GB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6  # bytes on macOS, KB on Linux
    stats = {"peak_cpu_rss_gb": round(rss_gb, 2)}
    if torch.cuda.is_available():
        stats["peak_gpu_mem_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        stats["peak_gpu_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    return stats
