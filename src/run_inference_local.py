"""Resumable local inference through Ollama's HTTP API.

Usage: python3 src/run_inference_local.py --model bielik --dataset all
       python3 src/run_inference_local.py --model bielik --dataset semeval --limit 2

Each output JSONL line is written as soon as that individual Ollama request completes. Re-running
the same command skips saved runs and generates only missing samples for each item and prompt.
"""
import argparse
import datetime
import json
import os
import time

from tqdm import tqdm

import llm_local as llm
from parse_output import parse
from prepare_data import load_yaml
from run_inference import build_prompt, check_prompts, item_seed, load_examples


def completed_runs(path, model_id):
    """Return output run IDs already saved per item, including partially completed items."""
    runs = {}
    if os.path.exists(path):
        with open(path, "rb") as f:
            content = f.read()
        lines = content.splitlines(keepends=True)
        valid_end = 0
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not line.endswith(b"\n"):
                    with open(path, "r+b") as f:
                        f.truncate(valid_end)
                    print(f"Discarded incomplete final JSONL line in {path}", flush=True)
                    break
                raise
            saved_model = row.get("ollama_model")
            if saved_model and saved_model != model_id:
                raise SystemExit(
                    f"Checkpoint {path} belongs to Ollama model {saved_model!r}, "
                    f"but config now selects {model_id!r}; use a new model key or output directory"
                )
            runs.setdefault(row["item_id"], set()).add(str(row["run"]))
            valid_end += len(line)
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                with open(path, "ab") as f:
                    f.write(b"\n")
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_local.yaml")
    parser.add_argument("--model", required=True, help="model key from config_local.yaml")
    parser.add_argument("--dataset", default="all", choices=["semeval", "mipd", "all"])
    parser.add_argument("--limit", type=int, help="only the first N items")
    parser.add_argument("--prompts", help="comma-separated prompt IDs (default: all)")
    parser.add_argument("--n-samples", type=int, help="override n_samples from the config")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    all_labels = load_yaml("prompts/labels.yaml")
    prompts = load_yaml("prompts/prompts.yaml")
    fewshot = load_yaml("prompts/fewshot.yaml")
    check_prompts(prompts)
    if args.prompts:
        wanted = args.prompts.split(",")
        assert set(wanted) <= {p["id"] for p in prompts}, f"unknown prompt IDs in {wanted}"
        prompts = [p for p in prompts if p["id"] in wanted]
    if args.model not in cfg["models"]:
        raise SystemExit(f"Unknown model key {args.model!r}; configure it under models in {args.config}")

    n_samples = args.n_samples or cfg["n_samples"]
    if n_samples < 1:
        raise SystemExit("--n-samples must be at least 1")
    expected_runs = [str(i) for i in range(n_samples)] + ["greedy"]
    model_id = cfg["models"][args.model]
    out_dir = f"{cfg['outputs_dir']}/raw/{args.model}"
    os.makedirs(out_dir, exist_ok=True)

    info_path = f"{out_dir}/run_info.json"
    run_info = {"model": args.model, "model_id": model_id, "backend": "ollama", "jobs": []}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            run_info = json.load(f)
    job = {
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args),
        "ollama_num_ctx": cfg.get("ollama_num_ctx", 16384),
        "hardware": llm.hardware_info(),
        "datasets": {},
    }
    run_info["jobs"].append(job)

    def save_run_info():
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2)

    model, tokenizer, job["load_info"] = llm.load_model(model_id)
    decode = llm.make_decode(tokenizer)
    print(f"Connected to Ollama model {model_id}: {job['load_info']}", flush=True)
    warmup_start = time.perf_counter()
    llm.generate_one(model, "Odpowiedz jednym słowem: tak.", "warmup", 0, 1, 0, 1,
                     do_sample=False, logprobs=False, num_ctx=job["ollama_num_ctx"])
    job["warmup_time_s"] = round(time.perf_counter() - warmup_start, 2)
    save_run_info()

    for dataset in (["semeval", "mipd"] if args.dataset == "all" else [args.dataset]):
        labels = all_labels[dataset]["labels"]
        unit = all_labels[dataset]["unit_pl"]
        max_new_tokens = 40 + len(labels) * cfg["max_new_tokens_per_label"]
        sampled = {
            "do_sample": True,
            "temperature": cfg["temperature"],
            "top_p": cfg["top_p"],
            "top_k": 0,
            "max_new_tokens": max_new_tokens,
        }
        greedy = {"do_sample": False, "max_new_tokens": max_new_tokens}
        split_path = f"{cfg['data']['splits_dir']}/{dataset}_calibration.jsonl"
        with open(split_path, encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        if args.limit is not None:
            items = items[: args.limit]
        examples = load_examples(dataset, cfg, labels, fewshot) if any(p["type"] == "C" for p in prompts) else []
        stats = job["datasets"].setdefault(dataset, {"wall_time_s": 0.0})
        llm.reset_peak_memory()
        os.makedirs(f"{out_dir}/{dataset}", exist_ok=True)

        for prompt in prompts:
            path = f"{out_dir}/{dataset}/{prompt['id']}.jsonl"
            saved = completed_runs(path, model_id)
            fully_done = {item_id for item_id, runs in saved.items() if set(expected_runs) <= runs}
            todo = [it for it in items if it["item_id"] not in fully_done]
            saved_count = sum(len(saved.get(it["item_id"], set()) & set(expected_runs)) for it in items)
            print(
                f"Checkpoint {args.model} {dataset} {prompt['id']}: "
                f"{len(fully_done)}/{len(items)} items complete, "
                f"{saved_count}/{len(items) * len(expected_runs)} responses saved; resuming missing runs",
                flush=True,
            )
            t_prompt = time.perf_counter()

            for it in tqdm(todo, desc=f"{args.model} {dataset} {prompt['id']}",
                           initial=len(fully_done), total=len(items)):
                item_id = it["item_id"]
                done = saved.get(item_id, set())
                missing = [run for run in expected_runs if run not in done]
                seed = item_seed(item_id, cfg["seed"])
                text = build_prompt(prompt, labels, unit, it["text"], examples)

                for run_id in missing:
                    run = int(run_id) if run_id != "greedy" else "greedy"
                    is_sampled = run_id != "greedy"
                    run_seed = seed + run if is_sampled else seed
                    try:
                        output = llm.generate_one(
                            model, text, run, run_seed, max_new_tokens,
                            cfg["temperature"], cfg["top_p"],
                            do_sample=is_sampled, logprobs=True, num_ctx=job["ollama_num_ctx"],
                        )
                    except Exception as exc:
                        failure = {
                            "time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "dataset": dataset,
                            "prompt_id": prompt["id"],
                            "item_id": item_id,
                            "run": run,
                            "error": repr(exc),
                        }
                        with open(f"{out_dir}/failures.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(failure, ensure_ascii=False) + "\n")
                        print(f"FAILED {dataset} {prompt['id']} {item_id} run {run}: {exc!r}", flush=True)
                        break

                    parsed, errors = parse(output["text"], len(labels))
                    llm.add_decision_logprobs(parsed, output["token_ids"], output["step_lp01"], decode)
                    decoding = greedy if run_id == "greedy" else sampled
                    row = {
                        "model": args.model,
                        "dataset": dataset,
                        "prompt_id": prompt["id"],
                        "item_id": item_id,
                        "run": run,
                        "seed": seed,
                        "decoding": decoding,
                        "backend": "ollama",
                        "ollama_model": model_id,
                        "text": output["text"],
                        "parsed": parsed,
                        "parse_errors": errors,
                        "parse_ok": len(parsed) == len(labels),
                        "n_labels_parsed": len(parsed),
                        "truncated": output["truncated"],
                        "n_input_tokens": output["n_input_tokens"],
                        "n_output_tokens": output["n_output_tokens"],
                        "gen_time_s": output["gen_time_s"],
                    }
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                    done.add(run_id)
                    saved[item_id] = done

            stats["wall_time_s"] = round(stats["wall_time_s"] + time.perf_counter() - t_prompt, 2)
            stats.update(llm.memory_stats())
            save_run_info()

    job["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    save_run_info()
    print(f"Done. Outputs in {out_dir}; completed runs are checkpointed per JSONL line.", flush=True)


if __name__ == "__main__":
    main()
