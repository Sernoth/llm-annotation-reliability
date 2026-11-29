"""Prepare the calibration samples.

load -> remove few-shot example articles (SemEval) -> remove long texts -> stratified sample -> save

Calibration pools: SemEval-PL train paragraphs, MIPD validation articles.
Outputs:
  data/splits/{dataset}_calibration.jsonl       full items (contains text, git-ignored)
  data/splits/{dataset}_calibration_ids.txt     item IDs, one per line (committed, shared)
  results/{dataset}_length_filter.csv           per-label counts of kept vs removed items
  results/{dataset}_calibration_distribution.csv  per-label counts: pool vs sample

Usage: python src/prepare_data.py --config config.yaml [--dataset semeval|mipd|all]
"""
import argparse
import json
import os
from collections import Counter

# Match the model cache used by slurm/download_models.py on this machine.
os.environ.setdefault("HF_HOME", os.path.expanduser("~/hf_cache"))

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

CALIB_SPLIT = {"semeval": "train", "mipd": "validation"}


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_tsv(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").split("\t") for line in f]


def load_semeval(data_dir, split, labels):
    """Load SemEval-PL subtask 3 paragraphs. item_id = '{article_id}_{paragraph_no}'.

    In the train .template file some lines hold two paragraphs: the last paragraph of an article
    with the next article's ID glued to its end, then the next article's first paragraph number
    and text. These are split back into two paragraphs.
    """
    raw_to_id = {l["raw"]: l["id"] for l in labels}
    gold = {}
    for article_id, par, raw_labels in read_tsv(f"{data_dir}/{split}-labels-subtask-3.txt"):
        names = [x for x in raw_labels.split(",") if x]
        unknown = set(names) - set(raw_to_id)
        if unknown:
            raise ValueError(f"Unknown SemEval labels {unknown} in {article_id}_{par}")
        gold[(article_id, par)] = sorted(raw_to_id[x] for x in names)

    texts, n_merged = {}, 0
    for row in read_tsv(f"{data_dir}/{split}-labels-subtask-3.template"):
        if len(row) == 3:
            texts[(row[0], row[1])] = row[2]
        elif len(row) == 5:
            # row = [article, par, text + next_article_id, next_par, next_text]
            candidates = [a for (a, p) in gold if p == row[3] and row[2].endswith(a)]
            next_id = max(candidates, key=len)
            texts[(row[0], row[1])] = row[2][: -len(next_id)]
            texts[(next_id, row[3])] = row[4]
            n_merged += 1
        else:
            raise ValueError(f"Unexpected SemEval template line: {row[:2]}")
    missing = set(gold) - set(texts)
    if missing:
        raise ValueError(f"{len(missing)} SemEval paragraphs have no text, e.g. {sorted(missing)[:3]}")
    print(f"SemEval {split}: {len(gold)} paragraphs, {n_merged} merged template lines split", flush=True)
    return [{"item_id": f"{a}_{p}", "article_id": a, "text": texts[(a, p)], "labels": gold[(a, p)]}
            for (a, p) in gold]


def load_mipd(data_dir, split, labels):
    """Load MIPD articles. item_id = article_id = 'mipd_{split}_{row:05d}' (0-based CSV row)."""
    df = pd.read_csv(f"{data_dir}/{split}.csv")
    label_cols = [c for c in df.columns if c != "article"]
    raw_to_id = {l["raw"]: l["id"] for l in labels}
    if set(label_cols) != set(raw_to_id):
        raise ValueError(f"MIPD columns {label_cols} do not match labels.yaml")
    items = []
    for row, r in df.iterrows():
        item_id = f"mipd_{split}_{row:05d}"
        items.append({"item_id": item_id, "article_id": item_id, "text": r["article"],
                      "labels": sorted(raw_to_id[c] for c in label_cols if r[c])})
    print(f"MIPD {split}: {len(items)} articles", flush=True)
    return items


def load_items(dataset, split, cfg, labels):
    if dataset == "semeval":
        return load_semeval(cfg["data"]["semeval_dir"], split, labels)
    return load_mipd(cfg["data"]["mipd_dir"], split, labels)


def count_tokens(texts, cfg):
    """Max token count per text over the tokenizers of the evaluated models (config 'eval_models')."""
    counts = []
    for name in cfg["eval_models"]:
        hf_id = cfg["models"][name]
        tokenizer_args = {"fix_mistral_regex": True} if hf_id == "CYFRAGOVPL/PLLuM-12B-instruct-2412" else {}
        tok = AutoTokenizer.from_pretrained(hf_id, **tokenizer_args)
        counts.append([len(ids) for ids in tok(texts, add_special_tokens=False)["input_ids"]])
        print(f"  tokenized with {name}", flush=True)
    return np.max(np.array(counts), axis=0)


def label_counts(items, labels):
    """Per-label positive counts, plus 'none' (items without any label) and 'items'."""
    c = Counter(x for it in items for x in it["labels"])
    out = {l["raw"]: c[l["id"]] for l in labels}
    out["none"] = sum(1 for it in items if not it["labels"])
    out["items"] = len(items)
    return out


def strat_key(items, train_freq):
    """Rarest label of each item (by training frequency) or 'none'; keys with < 2 items -> 'rare'."""
    keys = [min(it["labels"], key=lambda x: (train_freq[x], x)) if it["labels"] else "none" for it in items]
    n = Counter(keys)
    return np.array([str(k) if n[k] >= 2 else "rare" for k in keys])


def sample(items, train_freq, size, seed):
    """Stratified sample of `size` items. SemEval paragraphs are sampled individually (not whole
    articles), so the sample spans many articles; article_id is kept for the clustered bootstrap."""
    chosen, _ = train_test_split(np.arange(len(items)), train_size=size,
                                 stratify=strat_key(items, train_freq), random_state=seed)
    return sorted((items[i] for i in chosen), key=lambda it: it["item_id"])


def prepare(dataset, cfg, labels, fewshot):
    split = CALIB_SPLIT[dataset]
    items = load_items(dataset, split, cfg, labels)
    train_items = items if split == "train" else load_items(dataset, "train", cfg, labels)
    train_freq = Counter(x for it in train_items for x in it["labels"])  # for the stratification key

    # Few-shot examples come from the train split. For SemEval that is also the calibration pool,
    # so every paragraph of an example article is removed first.
    shots = fewshot[dataset]
    assert shots["split"] == "train"
    shot_ids = {shots["none"], shots["two_labels"], *shots["per_label"].values()}
    shot_texts = {it["text"] for it in train_items if it["item_id"] in shot_ids}
    assert len(shot_texts) == len(shot_ids), "some few-shot IDs were not found in the train split"
    if dataset == "semeval":
        shot_articles = {i.split("_")[0] for i in shot_ids}
        before = len(items)
        items = [it for it in items if it["article_id"] not in shot_articles]
        print(f"Removed {before - len(items)} paragraphs from {len(shot_articles)} few-shot example articles", flush=True)

    # Remove (never truncate) texts longer than max_text_tokens.
    n_tok = count_tokens([it["text"] for it in items], cfg)
    limit = cfg["max_text_tokens"]
    kept = [it for it, n in zip(items, n_tok) if n <= limit]
    removed = [it for it, n in zip(items, n_tok) if n > limit]
    print(f"Length filter (max_text_tokens={limit}): removed {len(removed)}, kept {len(kept)}", flush=True)
    os.makedirs(cfg["results_dir"], exist_ok=True)
    pd.DataFrame({"kept": label_counts(kept, labels), "removed": label_counts(removed, labels)}).rename_axis("label") \
        .to_csv(f"{cfg['results_dir']}/{dataset}_length_filter.csv")

    # Stratified sample.
    sample_items = sample(kept, train_freq, cfg["calib_size"], cfg["seed"])
    leaked = [it["item_id"] for it in sample_items if it["item_id"] in shot_ids or it["text"] in shot_texts]
    assert not leaked, f"Few-shot examples in the calibration sample: {leaked}"
    n_articles = len({it["article_id"] for it in sample_items})
    print(f"Sample: {len(sample_items)} items from {n_articles} articles", flush=True)

    pool, samp = label_counts(kept, labels), label_counts(sample_items, labels)
    dist = pd.DataFrame({"n_pool": pool, "n_sample": samp}).rename_axis("label")
    dist["share_pool"] = (dist["n_pool"] / pool["items"]).round(4)
    dist["share_sample"] = (dist["n_sample"] / samp["items"]).round(4)
    dist.to_csv(f"{cfg['results_dir']}/{dataset}_calibration_distribution.csv")

    os.makedirs(cfg["data"]["splits_dir"], exist_ok=True)
    base = f"{cfg['data']['splits_dir']}/{dataset}_calibration"
    with open(f"{base}.jsonl", "w", encoding="utf-8") as f:
        for it in sample_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(f"{base}_ids.txt", "w", encoding="utf-8") as f:
        f.write("".join(it["item_id"] + "\n" for it in sample_items))
    print(f"Saved {base}.jsonl and {base}_ids.txt", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default="all", choices=["semeval", "mipd", "all"])
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    labels = load_yaml("prompts/labels.yaml")
    fewshot = load_yaml("prompts/fewshot.yaml")
    for dataset in (["semeval", "mipd"] if args.dataset == "all" else [args.dataset]):
        print(f"=== {dataset}", flush=True)
        prepare(dataset, cfg, labels[dataset]["labels"], fewshot)


if __name__ == "__main__":
    main()
