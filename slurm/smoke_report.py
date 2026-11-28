"""Quick check after the smoke job, on Eden, from the repository root:

    python slurm/smoke_report.py bielik

Per dataset and prompt: items done, share of outputs with all labels parsed, share truncated at
max_new_tokens, decision digits without a log-prob, and measured seconds per (item, prompt)
(one sampled call + one greedy call). The last column is an EXTRAPOLATION to the full calibration run.
"""
import json
import math
import os
import sys

import yaml

model = sys.argv[1]
with open("config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
total_h = 0.0
for dataset in ["semeval", "mipd"]:
    folder = f"{cfg['outputs_dir']}/raw/{model}/{dataset}"
    if not os.path.isdir(folder):
        continue
    print(f"== {model} / {dataset}")
    for name in sorted(os.listdir(folder)):
        with open(f"{folder}/{name}", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        calls = [r["gen_time_s"] for r in rows if r["run"] in (0, "greedy")]
        n_items = len({r["item_id"] for r in rows})
        no_logprob = sum(math.isnan(v["p1"]) for r in rows for v in r["parsed"].values())
        s_per_item = sum(calls) / n_items
        hours = s_per_item * cfg["calib_size"] / 3600
        total_h += hours
        print(f"  {name[:-6]}: {n_items} items | parse_ok {sum(r['parse_ok'] for r in rows) / len(rows):.0%}"
              f" | truncated {sum(r['truncated'] for r in rows) / len(rows):.0%}"
              f" | decision log-probs missing {no_logprob}"
              f" | {s_per_item:.1f} s per (item, prompt) | EXTRAPOLATED {cfg['calib_size']} items: {hours:.1f} h")
print(f"EXTRAPOLATION, full calibration run for {model}: {total_h:.1f} GPU hours (from the smoke-run timings)")
