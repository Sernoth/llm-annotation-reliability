"""Run one model over the calibration items with every prompt; resumable.

For each dataset -> prompt -> item: build the prompt, generate n_samples sampled outputs + 1 greedy,
parse them, and append one JSON line per output to outputs/raw/{model}/{dataset}/{prompt_id}.jsonl
(each line also holds its token counts and generation time).
Items that already have all outputs are skipped, so a killed job can simply be resubmitted.
Generation errors are logged to outputs/raw/{model}/failures.jsonl and retried on the next run.
outputs/raw/{model}/run_info.json gets one entry per job with what the output lines cannot hold:
hardware, model load time, warm-up time, wall time and peak memory per dataset.

Usage: python src/run_inference.py --model bielik [--dataset semeval|mipd|all] [--limit N]
                                   [--prompts A_v1,B_v2] [--n-samples K] [--config config.yaml]
"""
import argparse
import datetime
import hashlib
import json
import os
import time

from tqdm import tqdm

import llm
from parse_output import add_decision_logprobs, parse
from prepare_data import load_items, load_yaml


def check_prompts(prompts):
    """v1 and v2 of each prompt type must have byte-identical instruction text."""
    by_id = {p["id"]: p for p in prompts}
    for p in prompts:
        twin = by_id[p["id"].replace("_v1", "_v2")]
        for field in ["template", "example_template"]:
            assert p.get(field, "").encode() == twin.get(field, "").encode(), f"{p['id']} vs {twin['id']}: {field} differs"


def load_examples(dataset, cfg, labels, fewshot):
    """Few-shot examples in prompt order: none, one per label (label-id order), two labels."""
    shots = fewshot[dataset]
    by_id = {it["item_id"]: it for it in load_items(dataset, shots["split"], cfg, labels)}
    ids = [shots["none"], *[shots["per_label"][l["raw"]] for l in labels], shots["two_labels"]]
    return [by_id[i] for i in ids]


def build_prompt(prompt, labels, unit, text, examples):
    """Fill the template with str.replace (the JSON braces in the template need no escaping)."""
    lang = prompt["label_lang"]
    lines = []
    for l in labels:
        line = f"{l['id']}. {l['name_' + lang]}"
        if prompt["type"] == "B":
            line += f": {l['def_' + lang]}"
        lines.append(line)
    s = prompt["template"].replace("{unit}", unit).replace("{labels_block}", "\n".join(lines))
    if prompt["type"] == "C":
        blocks = []
        for k, ex in enumerate(examples, 1):
            answer = json.dumps({str(l["id"]): int(l["id"] in ex["labels"]) for l in labels})
            blocks.append(prompt["example_template"].replace("{k}", str(k)).replace("{text}", ex["text"])
                          .replace("{answer}", answer))
        s = s.replace("{examples_block}", "\n".join(blocks).rstrip("\n"))
    return s.replace("{text}", text)


def item_seed(item_id, base_seed):
    """Depends only on the item, so it is the same across models and prompts."""
    return base_seed + int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % 1_000_000


def completed_items(path, expected_runs):
    """item_ids whose output file already holds every expected run."""
    runs = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                runs.setdefault(r["item_id"], set()).add(r["run"])
    return {i for i, r in runs.items() if expected_runs <= r}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="all", choices=["semeval", "mipd", "all"])
    parser.add_argument("--limit", type=int, help="only the first N items (tests)")
    parser.add_argument("--prompts", help="comma-separated prompt ids (default: all)")
    parser.add_argument("--n-samples", type=int, help="override n_samples from the config (tests)")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    all_labels = load_yaml("prompts/labels.yaml")
    prompts = load_yaml("prompts/prompts.yaml")
    fewshot = load_yaml("prompts/fewshot.yaml")
    check_prompts(prompts)
    if args.prompts:
        wanted = args.prompts.split(",")
        assert set(wanted) <= {p["id"] for p in prompts}, f"unknown prompt ids in {wanted}"
        prompts = [p for p in prompts if p["id"] in wanted]
    n_samples = args.n_samples or cfg["n_samples"]
    expected_runs = set(range(n_samples)) | {"greedy"}
    hf_id = cfg["models"][args.model]
    out_dir = f"{cfg['outputs_dir']}/raw/{args.model}"
    os.makedirs(out_dir, exist_ok=True)

    # One run_info entry per job, appended to the entries of earlier (resumed) jobs.
    info_path = f"{out_dir}/run_info.json"
    run_info = {"model": args.model, "hf_id": hf_id, "jobs": []}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            run_info = json.load(f)
    job = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "args": vars(args),
           "hardware": llm.hardware_info(), "datasets": {}}
    run_info["jobs"].append(job)

    def save_run_info():
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(run_info, f, indent=2)

    model, tokenizer, job["load_info"] = llm.load_model(hf_id)
    decode = llm.make_decode(tokenizer)
    print(f"Loaded {hf_id}: {job['load_info']}", flush=True)
    t0 = time.perf_counter()  # warm-up call, timed separately and not used
    llm.generate(model, tokenizer, "Odpowiedz jednym słowem: tak.", 1, 0, 8, cfg["temperature"], cfg["top_p"], 1)
    job["warmup_time_s"] = round(time.perf_counter() - t0, 2)
    save_run_info()

    for dataset in (["semeval", "mipd"] if args.dataset == "all" else [args.dataset]):
        labels = all_labels[dataset]["labels"]
        unit = all_labels[dataset]["unit_pl"]
        max_new_tokens = 40 + len(labels) * cfg["max_new_tokens_per_label"]
        sampled = {"do_sample": True, "temperature": cfg["temperature"], "top_p": cfg["top_p"], "top_k": 0,
                   "max_new_tokens": max_new_tokens}
        greedy = {"do_sample": False, "max_new_tokens": max_new_tokens}
        with open(f"{cfg['data']['splits_dir']}/{dataset}_calibration.jsonl", encoding="utf-8") as f:
            items = [json.loads(line) for line in f][: args.limit]
        examples = load_examples(dataset, cfg, labels, fewshot) if any(p["type"] == "C" for p in prompts) else []
        stats = job["datasets"].setdefault(dataset, {"wall_time_s": 0.0})
        llm.reset_peak_memory()
        os.makedirs(f"{out_dir}/{dataset}", exist_ok=True)

        for prompt in prompts:
            path = f"{out_dir}/{dataset}/{prompt['id']}.jsonl"
            done = completed_items(path, expected_runs)
            todo = [it for it in items if it["item_id"] not in done]
            t_prompt = time.perf_counter()
            for it in tqdm(todo, desc=f"{args.model} {dataset} {prompt['id']}", initial=len(items) - len(todo),
                           total=len(items)):
                seed = item_seed(it["item_id"], cfg["seed"])
                text = build_prompt(prompt, labels, unit, it["text"], examples)
                try:
                    outputs = llm.generate(model, tokenizer, text, n_samples, seed, max_new_tokens,
                                           cfg["temperature"], cfg["top_p"], len(labels))
                except Exception as e:  # e.g. CUDA out of memory: log, skip, retried on the next run
                    with open(f"{out_dir}/failures.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                            "dataset": dataset, "prompt_id": prompt["id"],
                                            "item_id": it["item_id"], "error": repr(e)}) + "\n")
                    print(f"FAILED {dataset} {prompt['id']} {it['item_id']}: {e!r}", flush=True)
                    continue
                lines = []
                for o in outputs:
                    parsed, errors = parse(o["text"], len(labels))
                    add_decision_logprobs(parsed, o["token_ids"], o["step_lp01"], decode)
                    lines.append(json.dumps({
                        "model": args.model, "dataset": dataset, "prompt_id": prompt["id"], "item_id": it["item_id"],
                        "run": o["run"], "seed": seed, "decoding": greedy if o["run"] == "greedy" else sampled,
                        "text": o["text"], "parsed": parsed, "parse_errors": errors,
                        "parse_ok": len(parsed) == len(labels), "n_labels_parsed": len(parsed),
                        "truncated": o["truncated"], "n_input_tokens": o["n_input_tokens"],
                        "n_output_tokens": o["n_output_tokens"], "gen_time_s": o["gen_time_s"]}, ensure_ascii=False))
                with open(path, "a", encoding="utf-8") as f:  # all outputs of an item in one write
                    f.write("\n".join(lines) + "\n")
            stats["wall_time_s"] = round(stats["wall_time_s"] + time.perf_counter() - t_prompt, 2)
            stats.update(llm.memory_stats())
            save_run_info()
    job["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    save_run_info()
    print(f"Done. Outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
