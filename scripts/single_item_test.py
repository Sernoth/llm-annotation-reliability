# %% [markdown]
# ## Test run: one item, one model, 10 reruns
# Uruchom z katalogu projektu: `python scripts/single_item_test.py`.
# Funkcje promptu i klienta Ollama pochodzą z `scripts/experiment.py`.

# %%
# ---------- ustawienia testu ----------
TEST_DATASET = "semeval"          # "semeval" | "mipd"
TEST_MODEL = "bielik-11b-v3.0"    # klucz z MODELS
TEST_PROMPT = "defs"              # "names" | "defs" | "rubric"
TEST_N = 10                       # liczba powtórzeń
TEST_SPLIT = "dev"                # semeval: "train"/"dev"; mipd: "val"/"test"
ITEM_PICK = 0                     # który z kolei "ciekawy" element (>=2 etykiety złote) weź; zmień, by zobaczyć inny
TEXT_OVERRIDE = None              # np. "Własny tekst po polsku..." -> pomija dane, bez etykiet złotych
# --------------------------------------
import time, itertools
from pathlib import Path
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import experiment as exp

SPECS = exp.SPECS
MODELS = exp.MODELS
build_messages = exp.build_messages
make_schema = exp.make_schema
ollama_chat = exp.ollama_chat
parse_output = exp.parse_output
load_mipd = exp.load_mipd

SEMEVAL_ROOT = PROJECT_ROOT / "data" / "SemEval"
SEMEVAL_LANGUAGE = "po"  # polski; katalog w data/SemEval/data/


def load_semeval(split, language=SEMEVAL_LANGUAGE):
    """Wczytaj akapity i złote etykiety SemEval 2023 Subtask 3.

    Źródła: data/SemEval/data/{language}/{split}-labels-subtask-3[.txt|.template]
    Zwraca (wiersze item_id/text, macierz binarna etykiet) jak loader eksperymentu.
    """
    if split not in {"train", "dev"}:
        raise ValueError("SemEval gold labels są dostępne tu tylko dla splitów 'train' i 'dev'.")

    data_dir = SEMEVAL_ROOT / "data" / language
    labels_path = data_dir / f"{split}-labels-subtask-3.txt"
    texts_path = data_dir / f"{split}-labels-subtask-3.template"
    techniques_path = SEMEVAL_ROOT / "scorers" / "techniques_subtask3.txt"
    for path in (labels_path, texts_path, techniques_path):
        if not path.is_file():
            raise FileNotFoundError(f"Nie znaleziono pliku SemEval: {path}")

    def read_tsv(path):
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                parts = line.rstrip("\n").split("\t", 2)
                rows.append(parts + [""] * (3 - len(parts)))
        return pd.DataFrame(rows, columns=["article_id", "par_id", "value"])

    labels = read_tsv(labels_path).rename(columns={"value": "labels"})
    texts = read_tsv(texts_path).rename(columns={"value": "text"})
    df = labels.merge(texts, on=["article_id", "par_id"], how="left", validate="one_to_one")
    if df["text"].isna().any():
        raise ValueError(f"Brakuje tekstu dla {df['text'].isna().sum()} akapitów w {split}.")

    keys = SPECS["semeval"]["labels"]
    file_names = SPECS["semeval"]["file_names"]
    gold = pd.DataFrame(0, index=df.index, columns=keys, dtype=int)
    for row_idx, label_string in df["labels"].items():
        row_labels = [label for label in label_string.split(",") if label]
        for label in row_labels:
            key = file_names.get(exp.norm(label))
            if key is not None:
                gold.loc[row_idx, key] = 1

    items = pd.DataFrame({
        "item_id": df["article_id"].astype(str) + ":" + df["par_id"].astype(str),
        "text": df["text"],
    })
    return items, gold


keys = SPECS[TEST_DATASET]["labels"]

# 1) wybór elementu
gold_vec = None
if TEXT_OVERRIDE:
    item_id, text = "custom", TEXT_OVERRIDE
else:
    items_t, gold_t = (load_semeval(TEST_SPLIT) if TEST_DATASET == "semeval" else load_mipd(TEST_SPLIT))
    n_gold = gold_t.sum(1).values
    cand = np.where((n_gold >= 2) & (items_t.text.str.split().str.len().values <= 200))[0]   # krótkie, z >=2 technikami
    if len(cand) == 0:
        cand = np.where(n_gold >= 1)[0]
    if len(cand) == 0:
        raise ValueError(f"Brak akapitów z etykietą gold w SemEval {TEST_SPLIT}.")
    pick = cand[ITEM_PICK % len(cand)]
    item_id, text = items_t.item_id.iloc[pick], items_t.text.iloc[pick]
    gold_vec = gold_t.iloc[pick]
    mw = SPECS[TEST_DATASET]["max_words"]
    if mw:
        text = " ".join(text.split()[:mw])

print(f"item: {item_id} | dataset: {TEST_DATASET} | słów: {len(text.split())}")
print("tekst:", text[:600] + (" [...]" if len(text) > 600 else ""))
if gold_vec is not None:
    print("etykiety złote:", [k for k in keys if gold_vec[k] == 1])

# 2) TEST_N powtórzeń tym samym promptem (ta sama losowość co w głównym eksperymencie: temp/top_p, seed = SEED + run_idx)
system, user = build_messages(TEST_DATASET, TEST_PROMPT, text)
schema = make_schema(keys)
results, times = [], []
for r in range(1, TEST_N + 1):
    t0 = time.time()
    content, lps = ollama_chat(MODELS[TEST_MODEL], system, user, schema, r, len(keys))
    times.append(time.time() - t0)
    results.append(parse_output(content, lps, keys))
    print(f"  run {r:>2}/{TEST_N}  {times[-1]:5.1f}s  json_ok={results[-1]['ok']}", end="\r")
print(f"\nśredni czas jednego wywołania: {np.mean(times):.1f}s (pierwsze może być dłuższe - ładowanie modelu)")

# 3) tabela: etykieta x run (1 = technika obecna)
dec = pd.DataFrame({f"r{i+1}": r["dec"] for i, r in enumerate(results)}).reindex(keys)
summary = pd.DataFrame({
    "gold": [int(gold_vec[k]) if gold_vec is not None else np.nan for k in keys],
    "votes_1": dec.sum(1),
    "consistency": np.maximum(dec.sum(1), TEST_N - dec.sum(1)) / TEST_N,
    "majority": (2 * dec.sum(1) > TEST_N).astype(int),
    "mean_P(1)": pd.Series({k: np.nanmean([r["p1"][k] if r["p1"][k] is not None else np.nan for r in results]) for k in keys}),
    "mean_verb_conf": pd.Series({k: np.nanmean([r["conf"][k] if r["conf"][k] is not None else np.nan for r in results]) for k in keys}),
})
table = pd.concat([summary, dec], axis=1)
print("\nDecyzje per etykieta (tylko etykiety, na które model choć raz powiedział 1 lub które są złote):")
show = table[(table.votes_1 > 0) | (table.gold == 1)].sort_values(["votes_1"], ascending=False)
pd.set_option("display.width", 220)
print(show.round(2).to_string())

# 4) miary zmienności
sets = [frozenset(k for k in keys if r["dec"][k] == 1) for r in results]
jac = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in itertools.combinations(sets, 2)]
labs_unstable = int(((dec.sum(1) > 0) & (dec.sum(1) < TEST_N)).sum())
print(f"\nJSON poprawny: {sum(r['ok'] for r in results)}/{TEST_N} runów")
print(f"liczba różnych zestawów etykiet w {TEST_N} runach: {len(set(sets))}")
print(f"średnia zgodność par runów (Jaccard zestawów etykiet): {np.mean(jac):.2f}")
print(f"etykiety niestabilne (nie jednomyślne, tylko te z >=1 głosem): {labs_unstable} z {len(keys)}")
print(f"średnia liczba etykiet na run: {np.mean([len(s) for s in sets]):.1f}  (min {min(map(len, sets))}, max {max(map(len, sets))})")
if gold_vec is not None:
    maj = np.array([summary.majority.values]); g = np.array([summary.gold.values.astype(int)])
    tp = int(((maj == 1) & (g == 1)).sum()); fp = int(((maj == 1) & (g == 0)).sum()); fn = int(((maj == 0) & (g == 1)).sum())
    print(f"głos większościowy vs gold: TP={tp} FP={fp} FN={fn}")

# 5) zapis wyników i wykres stabilności
safe_item_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(item_id))
out_dir = PROJECT_ROOT / "outputs" / "single_item_test"
out_dir.mkdir(parents=True, exist_ok=True)
file_stem = f"{TEST_DATASET}_{TEST_SPLIT}_{safe_item_id}_{TEST_MODEL}"

csv_table = table.copy()
csv_table.index.name = "label_id"
csv_table.insert(0, "label_name", [SPECS[TEST_DATASET]["display"].get(k, k) for k in csv_table.index])
csv_path = out_dir / f"{file_stem}_labels.csv"
csv_table.to_csv(csv_path, encoding="utf-8-sig")

run_names = [f"r{i + 1}" for i in range(TEST_N)]
jaccard_matrix = pd.DataFrame(np.eye(TEST_N), index=run_names, columns=run_names)
for (i, set_a), (j, set_b) in itertools.combinations(enumerate(sets), 2):
    similarity = len(set_a & set_b) / len(set_a | set_b) if (set_a | set_b) else 1.0
    jaccard_matrix.iat[i, j] = jaccard_matrix.iat[j, i] = similarity
jaccard_path = out_dir / f"{file_stem}_jaccard.csv"
jaccard_matrix.to_csv(jaccard_path, encoding="utf-8-sig")

fig, (ax_votes, ax_jaccard) = plt.subplots(
    1, 2, figsize=(15, max(6, 0.32 * len(keys))),
    gridspec_kw={"width_ratios": [1.5, 1]}, constrained_layout=True,
)

ordered = summary.sort_values("votes_1", ascending=True)
vote_fractions = ordered["votes_1"] / TEST_N
stability = ordered["consistency"]
bars = ax_votes.barh(
    [SPECS[TEST_DATASET]["display"].get(k, k) for k in ordered.index],
    vote_fractions,
    color=plt.cm.RdYlGn(stability),
)
ax_votes.set_xlim(0, 1)
ax_votes.set_xticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
ax_votes.set_xlabel("Wywołania z decyzją: obecna (1)")
ax_votes.set_title("Częstość decyzji 1\n(kolor: stabilność etykiety)")
ax_votes.grid(axis="x", alpha=0.25)
for bar, frac in zip(bars, vote_fractions):
    ax_votes.text(min(frac + 0.015, 0.94), bar.get_y() + bar.get_height() / 2,
                  f"{frac:.0%}", va="center", fontsize=8)

heatmap = ax_jaccard.imshow(jaccard_matrix.values, vmin=0, vmax=1, cmap="YlGnBu")
ax_jaccard.set_xticks(range(TEST_N), run_names, rotation=45, ha="right")
ax_jaccard.set_yticks(range(TEST_N), run_names)
ax_jaccard.set_title("Podobieństwo zestawów etykiet\n(Jaccard; 1 = identyczne)")
fig.colorbar(heatmap, ax=ax_jaccard, label="Jaccard", fraction=0.046, pad=0.04)
fig.suptitle(
    f"Stabilność odpowiedzi: {item_id} | {TEST_MODEL} | {TEST_N} wywołań\n"
    f"Średni Jaccard: {np.mean(jac):.2f}", fontsize=13,
)
plot_path = out_dir / f"{file_stem}_stability.png"
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
plt.close(fig)

print(f"\nZapisano tabelę etykiet: {csv_path.relative_to(PROJECT_ROOT)}")
print(f"Zapisano macierz Jaccarda: {jaccard_path.relative_to(PROJECT_ROOT)}")
print(f"Zapisano wykres stabilności: {plot_path.relative_to(PROJECT_ROOT)}")
