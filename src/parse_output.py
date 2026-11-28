"""Parse model outputs and locate the decision-token log-probabilities.

Expected output: {"1": [0, 90], "2": [1, 65], ...} -- label id -> [decision 0/1, confidence 0-100].
A regex is used instead of json.loads: it tolerates text around the JSON and broken JSON,
and gives the character offset of every decision digit.

Run `python src/parse_output.py` for the self-test.
"""
import math
import re

PAIR = re.compile(r'"(\d+)"\s*:\s*\[\s*([01])\s*,\s*(\d{1,3})\s*\]')


def parse(text, n_labels):
    """Return (parsed, errors).

    parsed: {label_id: {"d": 0|1, "c": 0..100, "d_char_pos": offset of the decision digit}}.
    Missing labels are left out (treated as missing, not as negative). Ids outside 1..n_labels are
    ignored. If a label appears twice, the first occurrence is used. Confidence is clipped to 0-100.
    errors: list of short strings describing what went wrong (empty when the output is clean).
    """
    parsed, errors = {}, []
    for m in PAIR.finditer(text):
        label_id, d, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not 1 <= label_id <= n_labels:
            errors.append(f"unknown label id {label_id}")
            continue
        if label_id in parsed:
            errors.append(f"duplicate label {label_id}")
            continue
        if c > 100:
            errors.append(f"confidence {c} clipped to 100 for label {label_id}")
            c = 100
        parsed[label_id] = {"d": d, "c": c, "d_char_pos": m.start(2)}
    missing = [i for i in range(1, n_labels + 1) if i not in parsed]
    if not parsed:
        errors.append("no label found")
    elif missing:
        errors.append(f"missing labels {missing}")
    return parsed, errors


def add_decision_logprobs(parsed, token_ids, step_lp01, decode):
    """Add lp0, lp1 and p1 = exp(lp1) / (exp(lp1) + exp(lp0)) to every parsed label, in place.

    step_lp01[t] = (log P("0"), log P("1")) at generation step t, from the raw logits. The decision
    digit's token is found by decoding growing prefixes of the generated ids (simple, and robust to
    tokens that split multi-byte Polish characters). Only a token that decodes to exactly "0" or "1"
    is used; otherwise (e.g. the digit was merged with a space or bracket) the values are NaN.
    """
    prefix_len = [len(decode(token_ids[: i + 1])) for i in range(len(token_ids))]
    for v in parsed.values():
        t = next((i for i, n in enumerate(prefix_len) if n > v["d_char_pos"]), None)
        if t is None or decode([token_ids[t]]) not in ("0", "1"):
            v["lp0"] = v["lp1"] = v["p1"] = math.nan
            continue
        lp0, lp1 = step_lp01[t]
        v["lp0"], v["lp1"] = lp0, lp1
        v["p1"] = math.exp(lp1) / (math.exp(lp1) + math.exp(lp0))


def _self_test():
    # 1) Clean output.
    p, e = parse('{"1": [0, 90], "2": [1, 65], "3": [0, 100]}', 3)
    assert p[1] == {"d": 0, "c": 90, "d_char_pos": 7} and p[2]["d"] == 1 and p[3]["c"] == 100 and e == []

    # 2) Extra text and a markdown fence around compact JSON.
    p, e = parse('Oto odpowiedź:\n```json\n{"1":[1,80],"2":[0,95]}\n```\nDziękuję.', 2)
    assert set(p) == {1, 2} and p[1]["d"] == 1 and e == []

    # 3) Missing label -> left out, not negative; reported.
    p, e = parse('{"1": [0, 90], "3": [1, 40]}', 3)
    assert set(p) == {1, 3} and e == ["missing labels [2]"]

    # 4) Malformed: decision 2, missing confidence, prose only -> nothing usable.
    p, e = parse('{"1": [2, 90], "2": [1], "3": "tak"}', 3)
    assert p == {} and e == ["no label found"]
    p, e = parse("Nie potrafię ocenić tego tekstu.", 3)
    assert p == {} and e == ["no label found"]

    # 5) Confidence > 100 clipped, duplicate key (first wins), unknown id ignored.
    p, e = parse('{"1": [1, 150], "1": [0, 10], "2": [0, 50], "9": [1, 50]}', 2)
    assert p[1]["d"] == 1 and p[1]["c"] == 100 and p[2]["c"] == 50 and len(e) == 3

    # 6) Decision log-probs with a toy tokenizer whose tokens are strings.
    vocab = ['{"', '1', '":', ' [', '0', ',', ' 90', '],', ' "', '2', '":', ' [1', ', 65', ']}']
    ids = list(range(len(vocab)))
    decode = lambda xs: "".join(vocab[i] for i in xs)
    text = decode(ids)                                  # {"1": [0, 90], "2": [1, 65]}
    p, e = parse(text, 2)
    lp = [(-9.0, -9.0)] * len(ids)
    lp[4] = (math.log(0.8), math.log(0.2))              # step where "0" was generated
    add_decision_logprobs(p, ids, lp, decode)
    assert abs(p[1]["p1"] - 0.2) < 1e-9                 # read at step 4, where "0" was generated
    assert math.isnan(p[2]["p1"])                       # "1" merged into " [1" -> NaN

    # 7) Character-level decode (as the mock backend uses) with Polish multi-byte text before the JSON.
    text = 'Pewność: {"1": [1, 70]}'
    ids = [ord(ch) for ch in text]
    decode = lambda xs: "".join(map(chr, xs))
    p, _ = parse(text, 1)
    lp = [(math.log(0.3), math.log(0.7))] * len(ids)
    add_decision_logprobs(p, ids, lp, decode)
    assert abs(p[1]["p1"] - 0.7) < 1e-9
    print("parse_output self-test: all 7 cases passed")


if __name__ == "__main__":
    _self_test()
