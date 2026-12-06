"""Build the decision table from the raw outputs, compute all signals and metrics, select prompts.

python src/evaluate.py --dataset semeval|mipd|all [--models bielik,pllum,gemma]
    -> results/{dataset}/*.csv, routing plots; error-analysis export to outputs/errors/ (private)
python src/evaluate.py --select-prompts
    -> results/prompt_selection.csv and prompts/selected.txt (needs every model on both datasets)

Decision table: one row per (model, prompt, item, label). The prediction is the majority vote of the
sampled outputs that contain the label; ties go to 0 (consistency 0.5). Pairs where no sampled output
contains the label are excluded from all metrics and counted (n_pairs_excluded in quality.csv).
Every signal is oriented so that higher = the majority decision is more likely correct.
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import metrics as M
from prepare_data import CALIB_SPLIT, load_yaml

KEYS = ["model", "prompt_id", "item_id", "label"]
SIGNALS = ["consistency", "logprob", "verbal", "prompt_entropy", "prompt_entropy_sel",
           "cross_model", "label_prior", "random"]
PROB_SIGNALS = ["verbal", "logprob"]  # probabilities of being correct -> ECE


def load_outputs(cfg, dataset, models):
    """All output lines of the given models; for a re-generated item the last line per run is kept."""
    rows = []
    for model in models:
        folder = f"{cfg['outputs_dir']}/raw/{model}/{dataset}"
        if not os.path.isdir(folder):
            print(f"  no outputs for {model} / {dataset}", flush=True)
            continue
        for name in sorted(os.listdir(folder)):
            with open(f"{folder}/{name}", encoding="utf-8") as f:
                rows += [json.loads(line) for line in f]
    if not rows:
        raise SystemExit(f"No outputs for {dataset} from models {models}")
    out = pd.DataFrame(rows)
    out["run"] = out["run"].astype(str)
    return out.drop_duplicates(["model", "prompt_id", "item_id", "run"], keep="last").reset_index(drop=True)


def binary_agreement(p):
    """1 - binary entropy (bits) of a share p of 1-decisions: 1 = all agree, 0 = an even split."""
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return 1 + p * np.log2(p) + (1 - p) * np.log2(1 - p)


def build_table(out, items, label_ids, selected, seed):
    """Decision table with gold, majority, greedy, correctness and all signals."""
    gold = {it["item_id"]: set(it["labels"]) for it in items}
    article = {it["item_id"]: it["article_id"] for it in items}

    def per_label(lines):
        return pd.DataFrame([(r.model, r.prompt_id, r.item_id, int(k), v["d"], v["c"], v["p1"])
                             for r in lines.itertuples() for k, v in r.parsed.items()], columns=KEYS + ["d", "c", "p1"])

    samples = per_label(out[out.run != "greedy"])
    greedy = per_label(out[out.run == "greedy"]).rename(columns={"d": "greedy"})[KEYS + ["greedy"]]
    grid = out[["model", "prompt_id", "item_id"]].drop_duplicates().merge(pd.DataFrame({"label": label_ids}), how="cross")
    agg = samples.groupby(KEYS).d.agg(n_valid="size", ones="sum").reset_index()
    t = grid.merge(agg, on=KEYS, how="left").fillna({"n_valid": 0, "ones": 0})
    excluded = t[t.n_valid == 0].groupby(["model", "prompt_id"]).size().to_dict()  # {(model, prompt): n}
    t = t[t.n_valid > 0].reset_index(drop=True)

    t["majority"] = (2 * t.ones > t.n_valid).astype(int)                      # ties -> 0
    t["consistency"] = np.maximum(t.ones, t.n_valid - t.ones) / t.n_valid     # ties -> 0.5
    s = samples.merge(t[KEYS + ["majority"]], on=KEYS)
    s["logprob"] = np.where(s.majority == 1, s.p1, 1 - s.p1)                  # P(majority decision)
    p1_verbal = np.where(s.d == 1, s.c / 100, 1 - s.c / 100)
    s["verbal"] = np.where(s.majority == 1, p1_verbal, 1 - p1_verbal)
    t = t.merge(s.groupby(KEYS)[["logprob", "verbal"]].mean().reset_index(), on=KEYS, how="left")
    t = t.merge(greedy, on=KEYS, how="left")  # greedy decision, used only for the greedy F1
    t["gold"] = [int(l in gold[i]) for i, l in zip(t.item_id, t.label)]
    t["article_id"] = t.item_id.map(article)
    t["correct"] = (t.majority == t.gold).astype(int)

    # Agreement of the majority decisions across prompts (same model, item, label).
    t["prompt_entropy"] = binary_agreement(t.groupby(["model", "item_id", "label"]).majority.transform("mean"))
    t["prompt_entropy_sel"] = np.nan
    if selected:
        sel = t.prompt_id.isin(selected)
        t.loc[sel, "prompt_entropy_sel"] = binary_agreement(
            t[sel].groupby(["model", "item_id", "label"]).majority.transform("mean"))

    # Share of the other models whose majority (same prompt, item, label) agrees.
    g = t.groupby(["prompt_id", "item_id", "label"]).majority
    others = g.transform("size") - 1
    ones_others = g.transform("sum") - t.majority
    agree = np.where(t.majority == 1, ones_others, others - ones_others)
    t["cross_model"] = np.where(others > 0, agree / others.clip(lower=1), np.nan)

    # Label prior: per-label accuracy of the majority, 5-fold cross-fitted over articles.
    rng = np.random.default_rng(seed)
    articles = rng.permutation(sorted(t.article_id.unique()))
    fold = t.article_id.map(dict(zip(articles, np.arange(len(articles)) % 5)))
    t["label_prior"] = np.nan
    for k in range(5):
        accuracy = t[fold != k].groupby(["model", "prompt_id", "label"]).correct.mean().rename("acc")
        t.loc[fold == k, "label_prior"] = t[fold == k].join(accuracy, on=["model", "prompt_id", "label"])["acc"]
    t["random"] = rng.random(len(t))
    return t, excluded


def item_table(t):
    """One row per (model, prompt, item): item F1 of the majority label set and mean label consistency."""
    rows = []
    for (model, prompt, item), d in t.groupby(["model", "prompt_id", "item_id"]):
        rows.append({"model": model, "prompt_id": prompt, "item_id": item, "article_id": d.article_id.iat[0],
                     "item_f1": M.item_f1(set(d.label[d.gold == 1]), set(d.label[d.majority == 1])),
                     "item_consistency": d.consistency.mean()})
    return pd.DataFrame(rows)


def spearman(d):
    if d.item_f1.nunique() < 2 or d.item_consistency.nunique() < 2:
        return np.nan
    return spearmanr(d.item_consistency, d.item_f1).statistic


def single_run_f1(o_sub, gold_map):
    """Mean (and std) macro-F1 and micro-F1 across individual stochastic runs (run != 'greedy')."""
    s_lines = o_sub[o_sub.run != "greedy"]
    recs = [
        (r.run, int(k), int(int(k) in gold_map[r.item_id]), v["d"])
        for r in s_lines.itertuples()
        for k, v in r.parsed.items()
    ]
    if not recs:
        return {
            "macro_f1_single_mean": np.nan,
            "macro_f1_single_std": np.nan,
            "micro_f1_single_mean": np.nan,
        }
    sdf = pd.DataFrame(recs, columns=["run", "label", "gold", "d"])
    macros, micros = [], []
    for _, dr in sdf.groupby("run"):
        macros.append(M.macro_f1(dr.label, dr.gold, dr.d))
        micros.append(M.micro_f1(dr.gold, dr.d))
    return {
        "macro_f1_single_mean": float(np.mean(macros)),
        "macro_f1_single_std": float(np.std(macros, ddof=1)) if len(macros) > 1 else 0.0,
        "micro_f1_single_mean": float(np.mean(micros)),
    }


def evaluate(dataset, cfg, models, labels):
    print(f"=== {dataset}", flush=True)
    res = f"{cfg['results_dir']}/{dataset}"
    os.makedirs(res, exist_ok=True)
    split = f"{dataset} {CALIB_SPLIT[dataset]}, calibration sample"
    with open(f"{cfg['data']['splits_dir']}/{dataset}_calibration.jsonl", encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    gold_map = {it["item_id"]: set(it["labels"]) for it in items}
    sel_path = cfg["selected_prompts_file"]
    selected = open(sel_path).read().split() if os.path.exists(sel_path) else []
    out = load_outputs(cfg, dataset, models)
    t, excluded = build_table(out, items, [l["id"] for l in labels], selected, cfg["seed"])
    B, seed = cfg["bootstrap_n"], cfg["seed"]
    label_name = {l["id"]: l["raw"] for l in labels}
    print(f"  {len(t)} decisions, models {sorted(t.model.unique())}", flush=True)

    def ci(fn, d):
        return M.cluster_bootstrap(fn, d, "article_id", B, seed)

    groups = [(m, p, d) for (m, p), d in t.groupby(["model", "prompt_id"])]
    groups += [(m, "pooled", d) for m, d in t.groupby("model")]
    quality, per_label, auroc, aurc, ece, spear, routing = [], [], [], [], [], [], []
    coverages = np.round(np.arange(0, 1 + 1e-9, cfg["routing_coverage_step"]), 4)
    for model, prompt, d in groups:
        print(f"  {model} {prompt}", flush=True)
        o = out[(out.model == model) & ((out.prompt_id == prompt) | (prompt == "pooled"))]
        n_excl = sum(n for (m, p), n in excluded.items() if m == model and prompt in (p, "pooled"))
        key = {"model": model, "prompt_id": prompt}
        f1_fn = lambda x: M.macro_f1(x.label, x.gold, x.majority)
        lo, hi = ci(f1_fn, d)
        dg = d[d.greedy.notna()]
        quality.append(key | {"macro_f1": f1_fn(d), "ci_low": lo, "ci_high": hi, "micro_f1": M.micro_f1(d.gold, d.majority),
                              "macro_f1_greedy": M.macro_f1(dg.label, dg.gold, dg.greedy.astype(int)),
                              "micro_f1_greedy": M.micro_f1(dg.gold, dg.greedy.astype(int)),
                              "parse_fail_rate": 1 - o.parse_ok.mean(), "n_items": d.item_id.nunique(),
                              "n_pairs": len(d), "n_pairs_excluded": n_excl} | single_run_f1(o, gold_map))
        f1_maj = M.per_label_f1(d.label, d.gold, d.majority)
        f1_greedy = M.per_label_f1(dg.label, dg.gold, dg.greedy.astype(int))
        for l in sorted(d.label.unique()):
            per_label.append(key | {"label": label_name[l], "f1_majority": f1_maj[l], "f1_greedy": f1_greedy.get(l, np.nan),
                                    "n_gold_pos": int(d.gold[d.label == l].sum())})
        for s in SIGNALS:
            if d[s].isna().all():  # e.g. cross_model with one model, prompt_entropy_sel on unselected prompts
                continue
            for subset, ds in [("all", d), ("gold_pos", d[d.gold == 1]), ("gold_neg", d[d.gold == 0])]:
                fn = lambda x, s=s: M.auroc(x.correct, x[s])
                lo, hi = ci(fn, ds) if len(ds) else (np.nan, np.nan)
                auroc.append(key | {"signal": s, "subset": subset, "auroc": fn(ds) if len(ds) else np.nan,
                                    "ci_low": lo, "ci_high": hi, "n": int(ds[s].notna().sum()),
                                    "n_correct": int(ds.correct[ds[s].notna()].sum())})
            fn = lambda x, s=s: M.aurc(x.correct, x[s])
            lo, hi = ci(fn, d)
            aurc.append(key | {"signal": s, "aurc": fn(d), "ci_low": lo, "ci_high": hi, "n": int(d[s].notna().sum())})
            if s in PROB_SIGNALS:
                ece.append(key | {"signal": s, "ece": M.ece(d[s], d.correct), "n": int(d[s].notna().sum())})
            if prompt != "pooled":
                for r in M.routing_curve(d.item_id, d.label, d.gold, d.majority, d[s], coverages, seed):
                    routing.append(key | {"signal": s} | r)
        it = item_table(d)
        lo, hi = ci(spearman, it)
        spear.append(key | {"spearman_rho": spearman(it), "ci_low": lo, "ci_high": hi, "n_items": len(it)})

    def save(rows, name):
        pd.DataFrame(rows).assign(split=split).to_csv(f"{res}/{name}", index=False)

    save(quality, "quality.csv"); save(per_label, "per_label_f1.csv"); save(auroc, "auroc.csv")
    save(aurc, "aurc.csv"); save(ece, "ece.csv")
    save(spear, "item_spearman.csv"); save(routing, "routing.csv")
    plot_routing(pd.DataFrame(routing), selected, dataset, res)
    save(variability(t), "variability.csv"); save(prompt_pairs(t), "prompt_pairs.csv")
    save(label_language(t, ci), "label_language.csv")
    save(runtime(cfg, out, dataset, selected), "runtime.csv")
    export_errors(t, items, label_name, cfg, dataset)
    print(f"  results in {res}/", flush=True)


def plot_routing(r, selected, dataset, res):
    """Per model: hybrid macro-F1 and share of items needing review vs coverage, mean over prompts."""
    prompts = selected or sorted(r.prompt_id.unique())
    r = r[r.prompt_id.isin(prompts)]
    for model, d in r.groupby("model"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for s, ds in d.groupby("signal"):
            mean = ds.groupby("coverage")[["hybrid_macro_f1", "share_items_review"]].mean()
            style = dict(lw=2.2) if s == "consistency" else dict(lw=1, ls="--" if s == "random" else "-")
            axes[0].plot(mean.index, mean.hybrid_macro_f1, label=s, **style)
            axes[1].plot(mean.index, mean.share_items_review, label=s, **style)
        axes[0].set(xlabel="decision coverage (share accepted from the model)", ylabel="hybrid macro-F1")
        axes[1].set(xlabel="decision coverage (share accepted from the model)", ylabel="share of items needing review")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Routing, {dataset} calibration sample, {model} (mean over prompts {', '.join(prompts)})", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{res}/routing_{dataset}_{model}.png", dpi=130)
        plt.close(fig)


def variability(t):
    return [{"model": m, "prompt_id": p, "mean_consistency": d.consistency.mean(),
             "share_unanimous": (d.consistency == 1).mean(), "mean_valid_samples": d.n_valid.mean()}
            for (m, p), d in t.groupby(["model", "prompt_id"])]


def prompt_pairs(t):
    """Share of (item, label) pairs on which two prompts' majority decisions agree."""
    rows = []
    for m, d in t.groupby("model"):
        wide = d.pivot_table(index=["item_id", "label"], columns="prompt_id", values="majority")
        for a, b in itertools.combinations(wide.columns, 2):
            both = wide[[a, b]].dropna()
            rows.append({"model": m, "prompt_a": a, "prompt_b": b, "agreement": (both[a] == both[b]).mean(), "n": len(both)})
    return rows


def label_language(t, ci):
    """v2 (Polish) minus v1 (English) per prompt type: macro-F1 and consistency AUROC, paired bootstrap CI."""
    rows = []
    for m, d in t.groupby("model"):
        for typ in "ABC":
            v1, v2 = f"{typ}_v1", f"{typ}_v2"
            dd = d[d.prompt_id.isin([v1, v2])]
            if set(dd.prompt_id) != {v1, v2}:
                continue
            for metric, fn in [("macro_f1", lambda x: M.macro_f1(x.label, x.gold, x.majority)),
                               ("auroc_consistency", lambda x: M.auroc(x.correct, x.consistency))]:
                delta = lambda x, fn=fn: fn(x[x.prompt_id == v2]) - fn(x[x.prompt_id == v1])
                lo, hi = ci(delta, dd)
                rows.append({"model": m, "type": typ, "metric": metric, "v1": fn(dd[dd.prompt_id == v1]),
                             "v2": fn(dd[dd.prompt_id == v2]), "delta_v2_minus_v1": delta(dd), "ci_low": lo, "ci_high": hi})
    return rows


def runtime(cfg, out, dataset, selected):
    """Measured runtime per (model, prompt): seconds per (item, prompt) = one sampled + one greedy
    generate() call, and tokens/s. Model-level measurements come from run_info.json. The last column
    is an EXTRAPOLATION: held-out items x the selected prompts at the measured seconds per (item, prompt)."""
    rows = []
    for (m, p), o in out.groupby(["model", "prompt_id"]):
        calls = o[o.run.isin(["0", "greedy"])]  # the 5 sampled outputs share one call; read it once
        gen = calls.gen_time_s.sum()
        rows.append({"model": m, "prompt_id": p, "n_items": o.item_id.nunique(),
                     "s_per_item_prompt": gen / o.item_id.nunique(),
                     "input_tokens_per_s": calls.n_input_tokens.sum() / gen if gen else np.nan,
                     "output_tokens_per_s": o.n_output_tokens.sum() / gen if gen else np.nan})
    r = pd.DataFrame(rows)
    for m in r.model.unique():
        with open(f"{cfg['outputs_dir']}/raw/{m}/run_info.json", encoding="utf-8") as f:
            jobs = json.load(f)["jobs"]
        ds = [j["datasets"][dataset] for j in jobs if dataset in j["datasets"]]
        s_prompt = r[r.model == m].set_index("prompt_id").s_per_item_prompt
        prompts = selected or list(s_prompt.index)
        model_info = {"gpu": jobs[0]["hardware"].get("gpu_name", "CPU"), "load_time_s": jobs[0]["load_info"]["load_time_s"],
                      "wall_hours_measured": sum(x["wall_time_s"] for x in ds) / 3600,
                      "peak_gpu_mem_allocated_gb": max(x.get("peak_gpu_mem_allocated_gb", np.nan) for x in ds),
                      "peak_gpu_mem_reserved_gb": max(x.get("peak_gpu_mem_reserved_gb", np.nan) for x in ds),
                      "peak_cpu_rss_gb": max(x["peak_cpu_rss_gb"] for x in ds),
                      "EXTRAPOLATION_heldout_hours": s_prompt[prompts].sum() * cfg["heldout_sizes"][dataset] / 3600}
        for k, v in model_info.items():
            r.loc[r.model == m, k] = v
    return r


def export_errors(t, items, label_name, cfg, dataset):
    """40 random misclassified decisions with their text, for manual grouping (PRIVATE: outputs/errors/)."""
    wrong = t[t.correct == 0].sample(n=min(40, int((t.correct == 0).sum())), random_state=cfg["seed"])
    text = {it["item_id"]: it["text"] for it in items}
    wrong = wrong.assign(label_name=wrong.label.map(label_name), text=wrong.item_id.map(text))
    os.makedirs(f"{cfg['outputs_dir']}/errors", exist_ok=True)
    cols = ["model", "prompt_id", "item_id", "label_name", "gold", "majority", "consistency", "verbal", "logprob", "text"]
    wrong[cols].to_csv(f"{cfg['outputs_dir']}/errors/{dataset}_errors.csv", index=False)


def select_prompts(cfg, models, all_labels, prompts):
    """One prompt per type: the variant (v1 English / v2 Polish) with the higher majority-vote macro-F1,
    averaged over models x datasets with equal weight. Within 0.01: lower parse-failure rate; then v1.
    Never uses AUROC or any other confidence-signal metric."""
    rows = []
    for dataset in ["semeval", "mipd"]:
        with open(f"{cfg['data']['splits_dir']}/{dataset}_calibration.jsonl", encoding="utf-8") as f:
            items = [json.loads(line) for line in f]
        out = load_outputs(cfg, dataset, models)
        n_runs = cfg["n_samples"] + 1
        for m in models:
            for p in prompts:
                n = int(((out.model == m) & (out.prompt_id == p["id"])).sum())
                if n != len(items) * n_runs:
                    raise SystemExit(f"Prompt selection needs complete outputs: {m} / {dataset} / {p['id']} "
                                     f"has {n} of {len(items) * n_runs} outputs")
        t, _ = build_table(out, items, [l["id"] for l in all_labels[dataset]["labels"]], [], cfg["seed"])
        for (m, p), d in t.groupby(["model", "prompt_id"]):
            o = out[(out.model == m) & (out.prompt_id == p)]
            rows.append({"dataset": dataset, "model": m, "prompt_id": p,
                         "macro_f1": M.macro_f1(d.label, d.gold, d.majority), "parse_fail_rate": 1 - o.parse_ok.mean()})
    mean = pd.DataFrame(rows).groupby("prompt_id")[["macro_f1", "parse_fail_rate"]].mean()
    chosen = []
    for typ in "ABC":
        v1, v2 = mean.loc[f"{typ}_v1"], mean.loc[f"{typ}_v2"]
        if abs(v1.macro_f1 - v2.macro_f1) > 0.01:
            pick = f"{typ}_v1" if v1.macro_f1 > v2.macro_f1 else f"{typ}_v2"
        else:
            pick = f"{typ}_v2" if v2.parse_fail_rate < v1.parse_fail_rate else f"{typ}_v1"
        chosen.append(pick)
    mean["selected"] = mean.index.isin(chosen)
    mean["split"] = "semeval train + mipd validation, calibration samples; mean over models x datasets"
    mean.to_csv(f"{cfg['results_dir']}/prompt_selection.csv")
    with open(cfg["selected_prompts_file"], "w") as f:
        f.write("\n".join(chosen) + "\n")
    print(mean.drop(columns="split").round(4).to_string())
    print(f"Selected: {chosen} -> {cfg['selected_prompts_file']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default="all", choices=["semeval", "mipd", "all"])
    parser.add_argument("--models", help="comma-separated (default: eval_models in the config)")
    parser.add_argument("--select-prompts", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    models = args.models.split(",") if args.models else cfg["eval_models"]
    all_labels = load_yaml("prompts/labels.yaml")
    os.makedirs(cfg["results_dir"], exist_ok=True)
    if args.select_prompts:
        select_prompts(cfg, models, all_labels, load_yaml("prompts/prompts.yaml"))
        return
    for dataset in (["semeval", "mipd"] if args.dataset == "all" else [args.dataset]):
        evaluate(dataset, cfg, models, all_labels[dataset]["labels"])


if __name__ == "__main__":
    main()