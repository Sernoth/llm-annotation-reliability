"""Pure metric functions on numpy arrays / pandas frames. Definitions are stated for the report."""
import numpy as np
from scipy.stats import rankdata


def auroc(correct, score):
    """AUROC of `score` for predicting `correct` (1 = the decision is correct); ties count 1/2.
    Computed with the Mann-Whitney rank formula, which gives the same value as sklearn's roc_auc_score
    and is much faster inside the bootstrap. NaN scores are dropped.
    Returns NaN when fewer than one correct and one wrong decision remain."""
    correct, score = np.asarray(correct), np.asarray(score, float)
    keep = ~np.isnan(score)
    correct, score = correct[keep] == 1, score[keep]
    n1 = correct.sum()
    n0 = len(correct) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = rankdata(score)  # average ranks for ties
    return float((ranks[correct].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def per_label_f1(label, gold, pred):
    """F1 = 2TP / (2TP + FP + FN) per label, from long-format (label, gold, pred) arrays.
    NaN for a label with no gold and no predicted positive (F1 undefined)."""
    label, gold, pred = map(np.asarray, (label, gold, pred))
    out = {}
    for l in np.unique(label):
        g, p = gold[label == l], pred[label == l]
        tp, fp, fn = np.sum((g == 1) & (p == 1)), np.sum((g == 0) & (p == 1)), np.sum((g == 1) & (p == 0))
        out[l] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else np.nan
    return out


def macro_f1(label, gold, pred):
    """Mean per-label F1 over the labels where F1 is defined (at least one gold or predicted positive)."""
    return np.nanmean(list(per_label_f1(label, gold, pred).values()) or [np.nan])


def micro_f1(gold, pred):
    """F1 over all (item, label) decisions pooled: 2*sum(TP) / (2*sum(TP) + sum(FP) + sum(FN))."""
    gold, pred = np.asarray(gold), np.asarray(pred)
    tp, fp, fn = np.sum((gold == 1) & (pred == 1)), np.sum((gold == 0) & (pred == 1)), np.sum((gold == 1) & (pred == 0))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else np.nan


def item_f1(gold_set, pred_set):
    """F1 between the gold and predicted label sets of one item; 1 when both sets are empty."""
    if not gold_set and not pred_set:
        return 1.0
    tp = len(gold_set & pred_set)
    return 2 * tp / (len(gold_set) + len(pred_set))


def aurc(correct, score):
    """Area under the risk-coverage curve. Accept decisions with score >= t for every distinct t
    (high to low; tied scores are accepted together): coverage = share accepted, risk = error rate
    among accepted. AURC = sum of risk x coverage increment; lower is better. Without ties this equals
    the mean risk over the top-1..top-n decisions. NaN scores are dropped."""
    correct, score = np.asarray(correct, float), np.asarray(score, float)
    keep = ~np.isnan(score)
    correct, score = correct[keep], score[keep]
    if len(score) == 0:
        return np.nan
    order = np.argsort(-score, kind="stable")
    score, errors = score[order], np.cumsum(1 - correct[order])
    k = np.flatnonzero(np.r_[score[1:] != score[:-1], True]) + 1  # accepted count at each distinct threshold
    coverage, risk = k / len(score), errors[k - 1] / k
    return float(np.sum(risk * np.diff(np.r_[0.0, coverage])))


def ece(prob, correct, n_bins=10):
    """Expected calibration error of `prob` as P(decision correct): 10 equal-width bins on [0, 1],
    ECE = sum over bins of (n_bin / n) * |accuracy_bin - mean prob_bin|. NaN probabilities are dropped."""
    prob, correct = np.asarray(prob, float), np.asarray(correct, float)
    keep = ~np.isnan(prob)
    prob, correct = prob[keep], correct[keep]
    if len(prob) == 0:
        return np.nan
    bins = np.minimum((prob * n_bins).astype(int), n_bins - 1)
    return float(sum(np.sum(bins == b) / len(prob) * abs(correct[bins == b].mean() - prob[bins == b].mean())
                     for b in np.unique(bins)))


def routing_curve(item, label, gold, pred, score, coverages, seed):
    """Simulated routing. For each coverage c, accept the round(c*n) decisions with the highest score
    (NaN scores last; ties broken by a fixed random order) and replace the rest with gold (a perfect
    human). Returns one dict per coverage: hybrid macro-F1, the number and share of items with at least
    one deferred label ("items needing review"), and the error rate among accepted positive and accepted
    negative predictions."""
    item, label, gold, pred = map(np.asarray, (item, label, gold, pred))
    score = np.asarray(score, float)
    tiebreak = np.random.default_rng(seed).random(len(score))
    order = np.lexsort((tiebreak, -np.where(np.isnan(score), -np.inf, score)))
    n_items = len(np.unique(item))
    rows = []
    for c in coverages:
        accepted = np.zeros(len(score), bool)
        accepted[order[: int(round(c * len(score)))]] = True
        hybrid = np.where(accepted, pred, gold)
        acc_pos, acc_neg = accepted & (pred == 1), accepted & (pred == 0)
        n_review = len(np.unique(item[~accepted]))
        rows.append({"coverage": round(float(c), 4), "hybrid_macro_f1": macro_f1(label, gold, hybrid),
                     "n_items_review": n_review, "share_items_review": n_review / n_items,
                     "n_accepted_pos": int(acc_pos.sum()), "n_accepted_neg": int(acc_neg.sum()),
                     "err_accepted_pos": float(np.mean(gold[acc_pos] != 1)) if acc_pos.any() else np.nan,
                     "err_accepted_neg": float(np.mean(gold[acc_neg] != 0)) if acc_neg.any() else np.nan})
    return rows


def cluster_bootstrap(fn, df, cluster_col, n, seed):
    """95% percentile CI of fn(df) over n bootstrap resamples of clusters (articles) with replacement.
    With the same seed and the same set of clusters, every call draws the same resamples, so CIs of
    different metrics -- and paired differences computed inside fn -- use identical resamples.
    NaN replicates (e.g. a resample with one class only) are dropped. Returns (ci_low, ci_high)."""
    groups = list(df.groupby(cluster_col, sort=True).indices.values())
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        values.append(fn(df.iloc[idx]))
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
