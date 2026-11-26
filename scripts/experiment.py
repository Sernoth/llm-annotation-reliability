# %% [markdown]
# # Is LLM self-consistency a usable signal for routing annotation work?
# Experiment code for the Phase-1 concept (Polish SemEval-2023 Task 3 + MIPD, local models via Ollama).
#
# **Modes** (set `MODE` in the config cell):
# - `demo`  – synthetic data + simulated LLM (no Ollama needed). Use it to check that the whole analysis runs.
# - `smoke` – real data + real Ollama, tiny sample, first model only. Use it to check data paths, prompts, logprobs.
# - `full`  – the full experiment from the report.
#
# **Before `smoke`/`full`:**
# ```
# ollama pull gemma3:12b
# ollama pull hf.co/speakleash/Bielik-11B-v3.0-Instruct-GGUF:Q4_K_M
# ollama pull hf.co/CYFRAGOVPL/PLLuM-12B-instruct-gguf:Q4_K_M
# # parallel requests (match WORKERS below), set BEFORE starting the server:
# OLLAMA_NUM_PARALLEL=2 ollama serve
# ```
# The model tags are my best guess – check `ollama list` and edit `MODELS` below.
# Token log-probabilities need a recent Ollama (`logprobs` in `/api/chat`); `preflight()` checks it.
# All raw model outputs are stored in SQLite, so an interrupted run **resumes** where it stopped.

# %%
# !pip install -q requests pandas numpy scipy scikit-learn matplotlib tqdm pyarrow
import os, re, json, time, math, hashlib, sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import matplotlib
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

try:
    from IPython.display import display
except Exception:  # plain python
    display = print

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# %% [markdown]
# ## 1. Configuration

# %%
MODE = "demo"  # "demo" | "smoke" | "full"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODELS = {  # short name -> Ollama tag (verify with `ollama list`)
    "bielik-11b-v3.0": "SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M",
    "pllum-12b": "hf.co/CYFRAGOVPL/PLLuM-12B-instruct-gguf:Q4_K_M",
    "gemma-3-12b-it": "gemma3:12b",
}
ACTIVE_MODELS = list(MODELS)[:1] if MODE == "smoke" else list(MODELS)

PROMPTS = ["names", "defs", "rubric"]   # technique names only | names+definitions | paraphrased rubric
PRIMARY_PROMPT = "defs"                 # used for plots / routing tables
N_RUNS = 5                              # stochastic reruns per prompt (run_idx 1..N_RUNS); run_idx 0 = greedy reference
TEMP, TOP_P, SEED = 0.7, 0.95, 42
WORKERS = 2                             # keep equal to OLLAMA_NUM_PARALLEL
NUM_CTX = 8192
NUM_PREDICT_PER_LABEL = 40
TOP_LOGPROBS = 5
TIMEOUT = 600
MIPD_MAX_WORDS = 1500                   # truncation of very long MIPD articles (document this deviation in the report)

SEMEVAL_DIR = Path("data/semeval2023_task3_pl")  # contains *train*articles*/ , *dev*articles*/ and *labels*subtask-3*.txt
MIPD_PATH = Path("data/mipd")                    # contains train/val/test csv|jsonl|parquet
MIPD_COLS = {}                                   # override if needed, e.g. {"text": "content", "id": "id", "labels": "techniques"}

SIZES = {
    "demo": dict(eval_semeval=150, eval_mipd=150, calib=60, boot=100),
    "smoke": dict(eval_semeval=8, eval_mipd=8, calib=8, boot=50),
    "full": dict(eval_semeval=None, eval_mipd=1000, calib=200, boot=1000),
}[MODE]
BOOT_B = SIZES["boot"]
TARGET_MACRO_F1 = 0.90   # routing operating point: lowest-workload threshold (on calibration data) reaching this hybrid macro-F1

OUT_DIR = Path("outputs"); OUT_DIR.mkdir(exist_ok=True)
DB_PATH = OUT_DIR / f"runs_{MODE}.sqlite"
print(MODE, ACTIVE_MODELS, SIZES)

# %% [markdown]
# ## 2. Label sets, definitions and rubrics
# **Replace the MIPD definitions with the official wording from the MIPD annotation guidelines** (the ones below are my short paraphrases).

# %%
def norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())

# (key, display name, name in SemEval files, definition, rubric question)
SEMEVAL_SPEC = [
 ("name_calling_labeling", "Name Calling or Labeling", "Name_Calling-Labeling",
  "Attacking a person, group or idea with a negative label, or glorifying it with a positive label, to evoke hate or admiration.",
  "Does the text stick an insulting or glorifying label on someone or something instead of arguing?"),
 ("guilt_by_association", "Guilt by Association", "Guilt_by_Association",
  "Discrediting a person or idea by associating it with a group, person or event viewed negatively.",
  "Does the text discredit someone by linking them to something or someone widely seen as bad?"),
 ("casting_doubt", "Casting Doubt", "Doubt",
  "Questioning the credibility of someone or something.",
  "Does the text try to make the reader doubt the credibility, competence or honesty of someone or something?"),
 ("appeal_to_hypocrisy", "Appeal to Hypocrisy", "Appeal_to_Hypocrisy",
  "Accusing a person or group of hypocrisy, i.e. of acting inconsistently with what they claim.",
  "Does the text accuse someone of saying one thing and doing another?"),
 ("questioning_reputation", "Questioning the Reputation", "Questioning_the_Reputation",
  "Attacking the character or reputation of a person or entity with strongly negative claims.",
  "Does the text attack someone's character or reputation (not just one specific act)?"),
 ("flag_waving", "Flag Waving", "Flag_Waving",
  "Playing on strong national, group or in-group feelings to justify or promote an action or idea.",
  "Does the text appeal to national or group pride/identity to push an idea?"),
 ("appeal_to_authority", "Appeal to Authority", "Appeal_to_Authority",
  "Claiming something is true because an authority or expert says so, without supporting evidence.",
  "Does the text rely on an authority or expert as the only reason to accept a claim?"),
 ("appeal_to_popularity", "Appeal to Popularity", "Appeal_to_Popularity",
  "Claiming something is true or good because many people believe it or do it.",
  "Does the text argue that something is right because most people think or do so?"),
 ("appeal_to_values", "Appeal to Values", "Appeal_to_Values",
  "Justifying an idea by linking it to values seen as positive (e.g. freedom, tradition, justice).",
  "Does the text justify a position by invoking positively viewed values?"),
 ("appeal_to_fear_prejudice", "Appeal to Fear or Prejudice", "Appeal_to_Fear-Prejudice",
  "Building support by instilling anxiety or panic, or by exploiting existing prejudices.",
  "Does the text try to frighten the reader or play on prejudices to win support?"),
 ("straw_man", "Straw Man", "Straw_Man",
  "Distorting the opponent's position and then refuting the distorted version.",
  "Does the text misrepresent an opposing view and then attack the misrepresentation?"),
 ("red_herring", "Red Herring", "Red_Herring",
  "Introducing irrelevant material to divert attention from the actual issue.",
  "Does the text bring in an irrelevant topic to distract from the real issue?"),
 ("whataboutism", "Whataboutism", "Whataboutism",
  "Discrediting an opponent's position by accusing them of hypocrisy without addressing their argument.",
  "Does the text answer a criticism by pointing at the critic's own faults ('what about...') instead of the argument?"),
 ("causal_oversimplification", "Causal Oversimplification", "Causal_Oversimplification",
  "Assuming a single cause for an issue that has multiple causes.",
  "Does the text blame one single cause for something that clearly has several?"),
 ("false_dilemma_no_choice", "False Dilemma or No Choice", "False_Dilemma-No_Choice",
  "Presenting only two options (or none) when more exist, e.g. 'with us or against us'.",
  "Does the text present a choice as having only two options, or no alternative at all?"),
 ("consequential_oversimplification", "Consequential Oversimplification", "Consequential_Oversimplification",
  "Claiming that a small step will lead to a chain of events ending in a disaster (slippery slope).",
  "Does the text claim that one step will inevitably trigger a chain of bad consequences?"),
 ("slogans", "Slogans", "Slogans",
  "A brief, striking phrase that may include labeling, stereotyping or emotional appeals.",
  "Does the text use a short, catchy, slogan-like phrase meant to stick in the mind?"),
 ("conversation_killer", "Conversation Killer", "Conversation_Killer",
  "Words or phrases that discourage critical thought and meaningful discussion.",
  "Does the text shut down discussion, e.g. by dismissing the topic or saying there is nothing to debate?"),
 ("appeal_to_time", "Appeal to Time", "Appeal_to_Time",
  "Claiming the proposed action should be taken now because the time is right (or it is too late otherwise).",
  "Does the text push for action by stressing that now is the moment (or the last chance)?"),
 ("loaded_language", "Loaded Language", "Loaded_Language",
  "Using words or phrases with strong emotional connotations to influence the audience.",
  "Does the text use emotionally charged words to sway the reader?"),
 ("obfuscation_vagueness", "Obfuscation, Intentional Vagueness or Confusion", "Obfuscation-Vagueness-Confusion",
  "Using deliberately vague statements so that the audience can interpret them in several ways.",
  "Is the text deliberately vague or confusing so that it can be read in many ways?"),
 ("exaggeration_minimisation", "Exaggeration or Minimisation", "Exaggeration-Minimisation",
  "Representing something as much larger/better/worse or much smaller than it really is.",
  "Does the text blow something out of proportion or play it down?"),
 ("repetition", "Repetition", "Repetition",
  "Repeating the same message over and over so the audience eventually accepts it.",
  "Does the text repeat the same message or phrase several times to drive it home?"),
]

# (key, display name, definition (REPLACE WITH OFFICIAL MIPD GUIDELINES), rubric question)
MIPD_SPEC = [
 ("cherry_picking", "Cherry picking", "Presenting only the facts or data that support a claim while ignoring contradicting ones.",
  "Does the article select only favourable facts and omit relevant counter-evidence?"),
 ("quote_mining", "Quote mining", "Quoting a person out of context or in a truncated form so the meaning changes.",
  "Does the article use a quote taken out of context so that it means something different?"),
 ("anecdote", "Anecdote", "Using a personal story or single example as evidence for a general claim.",
  "Does the article rely on one story or isolated case to support a general conclusion?"),
 ("whataboutism", "Whataboutism", "Deflecting criticism by pointing to a different (often unrelated) wrongdoing of the other side.",
  "Does the article answer criticism by pointing at someone else's faults instead of the issue?"),
 ("strawman", "Strawman", "Misrepresenting the opponent's position to make it easier to attack.",
  "Does the article distort an opposing view and then attack the distorted version?"),
 ("leading_questions", "Leading questions", "Questions phrased so that they suggest the desired answer or insinuate something.",
  "Does the article ask questions that insinuate an answer or a suspicion?"),
 ("appeal_to_emotion", "Appeal to emotion", "Evoking strong emotions (fear, anger, pity) in place of rational argument.",
  "Does the article try to provoke strong emotions rather than offer evidence?"),
 ("false_cause", "False cause", "Presenting a correlation or sequence of events as a causal relationship without justification.",
  "Does the article claim that one thing caused another without sound justification?"),
 ("exaggeration", "Exaggeration", "Overstating or distorting the scale, importance or consequences of something.",
  "Does the article overstate the size, importance or consequences of something?"),
 ("reference_error", "Reference error", "Referring to sources, studies or experts in a misleading, false or non-verifiable way.",
  "Does the article refer to sources or experts in a misleading, false or unverifiable way?"),
 ("misleading_clickbait", "Misleading clickbait", "A title or lead that promises or suggests something the article does not support.",
  "Does the title/lead suggest something the article body does not actually support?"),
]
MIPD_ALIASES = {
    "cherry_picking": ["cherrypicking"], "quote_mining": ["quotemining"], "anecdote": ["anecdote"],
    "whataboutism": ["whataboutism"], "strawman": ["strawman"],
    "leading_questions": ["leadingquestions", "leadingquestion"],
    "appeal_to_emotion": ["appealtoemotion", "emotionalcontent", "emotion"],
    "false_cause": ["falsecause"], "exaggeration": ["exaggeration"], "reference_error": ["referenceerror"],
    "misleading_clickbait": ["misleadingclickbait", "clickbait"],
}

SPECS = {
    "semeval": dict(
        labels=[s[0] for s in SEMEVAL_SPEC],
        display={s[0]: s[1] for s in SEMEVAL_SPEC},
        defn={s[0]: s[3] for s in SEMEVAL_SPEC},
        rubric={s[0]: s[4] for s in SEMEVAL_SPEC},
        file_names={norm(s[2]): s[0] for s in SEMEVAL_SPEC} | {norm(s[1]): s[0] for s in SEMEVAL_SPEC},
        intro="The text below is one paragraph of a Polish news article.",
        max_words=None),
    "mipd": dict(
        labels=[s[0] for s in MIPD_SPEC],
        display={s[0]: s[1] for s in MIPD_SPEC},
        defn={s[0]: s[2] for s in MIPD_SPEC},
        rubric={s[0]: s[3] for s in MIPD_SPEC},
        intro="The text below is a Polish web article.",
        max_words=MIPD_MAX_WORDS),
}

# %% [markdown]
# ## 3. Data loading
# - **SemEval-2023 Task 3 (PL)**: article files `article<ID>.txt` + a tab-separated span-level labels file
#   (`article_id, technique, start, end`); paragraphs = non-empty lines, labelled by overlapping spans.
# - **MIPD**: table files with article text and technique labels (binary columns *or* a list column).
#   Check `load_mipd` against the actual files of the repo and use `MIPD_COLS` to override column names.

# %%
def load_semeval(split):
    root = SEMEVAL_DIR
    if not root.exists():
        raise FileNotFoundError(f"{root} not found")
    art_dirs = [p for p in root.rglob("*") if p.is_dir() and split in p.name.lower() and "article" in p.name.lower()]
    lab_files = [p for p in root.rglob("*.txt") if split in p.name.lower() and "label" in p.name.lower()
                 and ("subtask-3" in p.name.lower() or "subtask3" in p.name.lower()) and "template" not in p.name.lower()]
    if not art_dirs or not lab_files:
        raise FileNotFoundError(f"SemEval '{split}' articles dir or subtask-3 labels file not found under {root}")
    lab = pd.read_csv(lab_files[0], sep="\t", header=None, dtype=str)
    if lab.shape[1] < 4:
        raise ValueError("expected span-level labels: article_id, technique, start, end")
    lab = lab.iloc[:, :4]; lab.columns = ["art", "tech", "start", "end"]
    lab["start"] = lab["start"].astype(int); lab["end"] = lab["end"].astype(int)
    lookup = SPECS["semeval"]["file_names"]; keys = SPECS["semeval"]["labels"]
    unknown = sorted(set(lab.tech) - {t for t in lab.tech if norm(t) in lookup})
    if unknown:
        print("WARNING unknown technique names ignored:", unknown)
    spans = {a: g for a, g in lab.groupby("art")}
    rows, gold = [], []
    for f in sorted(art_dirs[0].glob("article*.txt")):
        art = re.sub(r"\D", "", f.stem)
        text = f.read_text(encoding="utf-8")
        off, pi = 0, 0
        g = spans.get(art)
        for line in text.split("\n"):
            ps, pe = off, off + len(line); off = pe + 1
            if not line.strip():
                continue
            vec = dict.fromkeys(keys, 0)
            if g is not None:
                for t, s, e in zip(g.tech, g.start, g.end):
                    if s < pe and e > ps and norm(t) in lookup:
                        vec[lookup[norm(t)]] = 1
            rows.append(dict(item_id=f"{art}_{pi}", source=art, text=line.strip())); gold.append(vec); pi += 1
    items = pd.DataFrame(rows)
    return items, pd.DataFrame(gold, index=items.item_id)


def _read_any(p):
    if p.suffix == ".csv": return pd.read_csv(p)
    if p.suffix == ".tsv": return pd.read_csv(p, sep="\t")
    if p.suffix == ".parquet": return pd.read_parquet(p)
    return pd.read_json(p, lines=(p.suffix == ".jsonl"))


def load_mipd(split):
    names = {"train": ["train"], "val": ["val", "dev", "valid"], "test": ["test"]}[split]
    files = [p for p in MIPD_PATH.rglob("*") if p.is_file() and p.suffix in {".csv", ".tsv", ".jsonl", ".json", ".parquet"}
             and any(n in p.stem.lower() for n in names)]
    if not files:
        raise FileNotFoundError(f"MIPD '{split}' file not found under {MIPD_PATH}")
    df = _read_any(files[0]).reset_index(drop=True)
    cols = {c.lower(): c for c in df.columns}
    pick = lambda opts: next((cols[c] for c in opts if c in cols), None)
    text_col = MIPD_COLS.get("text") or pick(["text", "content", "body", "article", "article_text"])
    id_col = MIPD_COLS.get("id") or pick(["id", "article_id", "doc_id"])
    if text_col is None:
        raise ValueError(f"cannot find text column in {list(df.columns)}; set MIPD_COLS['text']")
    text = df[text_col].fillna("").astype(str)
    if "title" in cols and cols["title"] != text_col:
        text = df[cols["title"]].fillna("").astype(str) + "\n\n" + text
    ids = df[id_col].astype(str) if id_col else pd.Series(df.index.astype(str))
    keys = SPECS["mipd"]["labels"]
    gold = pd.DataFrame(0, index=range(len(df)), columns=keys)
    bin_cols = {k: c for c in df.columns for k, al in MIPD_ALIASES.items() if norm(c) in al}
    if len(bin_cols) >= 6:
        for k, c in bin_cols.items():
            gold[k] = (pd.to_numeric(df[c], errors="coerce").fillna(0) > 0).astype(int)
    else:
        lcol = MIPD_COLS.get("labels") or pick(["manipulation_techniques", "techniques", "manipulation", "labels"])
        if lcol is None:
            raise ValueError("cannot find technique labels; set MIPD_COLS['labels']")
        rev = {a: k for k, al in MIPD_ALIASES.items() for a in al}
        for i, v in enumerate(df[lcol]):
            toks = v if isinstance(v, (list, tuple, np.ndarray)) else re.split(r"[;,|]", re.sub(r"[\[\]'\"]", "", str(v)))
            for t in toks:
                if norm(t) in rev:
                    gold.loc[i, rev[norm(t)]] = 1
    items = pd.DataFrame(dict(item_id=ids.values, source=ids.values, text=text.values))
    gold.index = items.item_id
    return items, gold


def sample_by_source(items, n, seed):
    if n is None or n >= len(items):
        return np.arange(len(items))
    rng = np.random.default_rng(seed); srcs = items.source.unique(); rng.shuffle(srcs); chosen = []
    for s in srcs:
        chosen.extend(np.where(items.source.values == s)[0])
        if len(chosen) >= n:
            break
    return np.array(chosen[:n])


def stratified_sample(items, gold, n, seed):
    if n is None or n >= len(items):
        return np.arange(len(items))
    strata = np.minimum(gold.sum(1).values, 2)
    try:
        idx, _ = train_test_split(np.arange(len(items)), train_size=n, stratify=strata, random_state=seed)
    except ValueError:
        idx = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return np.sort(idx)


def assemble(calib, eval_):
    parts_i, parts_g = [], []
    for role, (it, g) in (("calib", calib), ("eval", eval_)):
        it = it.copy(); it["role"] = role; it["item_id"] = role + ":" + it["item_id"].astype(str)
        g = g.copy(); g.index = it["item_id"].values; g.index.name = "item_id"
        parts_i.append(it); parts_g.append(g)
    items = pd.concat(parts_i, ignore_index=True)
    return items, pd.concat(parts_g)


def make_demo(name, n_eval, n_calib, seed):
    keys = SPECS[name]["labels"]; rng = np.random.default_rng(seed)
    prev = np.linspace(0.25, 0.01, len(keys))
    out = {}
    for role, n in (("calib", n_calib), ("eval", n_eval)):
        g = (rng.random((n, len(keys))) < prev).astype(int)
        src = rng.integers(0, max(n // 4, 2), n)
        it = pd.DataFrame(dict(item_id=[str(i) for i in range(n)], source=[f"art{s}" for s in src],
                               text=[f"Przykladowy tekst {i}" for i in range(n)]))
        out[role] = (it, pd.DataFrame(g, columns=keys, index=it.item_id))
    return out["calib"], out["eval"]


def build_datasets():
    DS = {}
    for name in ("semeval", "mipd"):
        n_eval = SIZES["eval_semeval" if name == "semeval" else "eval_mipd"]; n_cal = SIZES["calib"]
        try:
            if MODE == "demo":
                calib, ev = make_demo(name, n_eval, n_cal, SEED)
            elif name == "semeval":
                tr_i, tr_g = load_semeval("train"); dv_i, dv_g = load_semeval("dev")
                ci = sample_by_source(tr_i, n_cal, SEED); ei = sample_by_source(dv_i, n_eval, SEED)
                calib = (tr_i.iloc[ci].reset_index(drop=True), tr_g.iloc[ci]); ev = (dv_i.iloc[ei].reset_index(drop=True), dv_g.iloc[ei])
            else:
                va_i, va_g = load_mipd("val"); te_i, te_g = load_mipd("test")
                ci = stratified_sample(va_i, va_g, n_cal, SEED); ei = stratified_sample(te_i, te_g, n_eval, SEED)
                calib = (va_i.iloc[ci].reset_index(drop=True), va_g.iloc[ci]); ev = (te_i.iloc[ei].reset_index(drop=True), te_g.iloc[ei])
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip {name}] {e}")
            continue
        items, gold = assemble(calib, ev)
        mw = SPECS[name]["max_words"]
        texts = {i: (" ".join(t.split()[:mw]) if mw else t) for i, t in zip(items.item_id, items.text)}
        DS[name] = dict(items=items, gold=gold, texts=texts, labels=SPECS[name]["labels"])
        print(name, items.role.value_counts().to_dict(), "| prevalence (eval):",
              gold.loc[items.item_id[items.role == "eval"]].mean().round(3).to_dict())
    return DS

# %% [markdown]
# ## 4. Prompts, JSON schema, Ollama client

# %%
SYSTEM = "You are an expert annotator of persuasion and manipulation techniques in Polish texts."

def build_messages(ds_name, variant, text):
    spec = SPECS[ds_name]; lines = []
    for k in spec["labels"]:
        if variant == "names":
            lines.append(f'- {k} ({spec["display"][k]})')
        elif variant == "defs":
            lines.append(f'- {k} ({spec["display"][k]}): {spec["defn"][k]}')
        else:
            lines.append(f'- {k}: {spec["rubric"][k]}')
    how = "Use the definitions to decide." if variant == "defs" else (
          "Answer each question for the text." if variant == "rubric" else "")
    user = (f'{spec["intro"]}\n'
            "For EACH technique id listed below decide whether the technique is present in the text. "
            f"{how}\n"
            'For every id return "decision" (1 = present, 0 = absent) and "confidence" '
            "(integer 0-100: how sure you are that your decision is correct). "
            "Return one JSON object whose keys are exactly the technique ids. No other text.\n\n"
            "Techniques:\n" + "\n".join(lines) + f'\n\nText:\n"""\n{text}\n"""')
    return SYSTEM, user


def make_schema(keys):
    item = {"type": "object",
            "properties": {"decision": {"type": "integer", "enum": [0, 1]}, "confidence": {"type": "integer"}},
            "required": ["decision", "confidence"]}
    return {"type": "object", "properties": {k: item for k in keys}, "required": list(keys)}


_session = requests.Session()

def ollama_chat(tag, system, user, schema, run_idx, n_keys):
    greedy = run_idx == 0
    payload = dict(
        model=tag, stream=False, format=schema, keep_alive="30m",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options=dict(temperature=0.0 if greedy else TEMP, top_p=1.0 if greedy else TOP_P, seed=SEED + run_idx,
                     num_ctx=NUM_CTX, num_predict=NUM_PREDICT_PER_LABEL * n_keys + 64),
        logprobs=True, top_logprobs=TOP_LOGPROBS)
    r = _session.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    lps = data.get("logprobs") or data.get("message", {}).get("logprobs")
    return data["message"]["content"], lps


def extract_p1(lps, keys):
    """P(decision=1) for each key from the token that carries the 0/1 decision (confidence and JSON tokens are ignored)."""
    out = dict.fromkeys(keys, None)
    if not lps:
        return out
    text, spans, pos = "", [], 0
    for t in lps:
        tok = t.get("token", ""); spans.append((pos, pos + len(tok))); pos += len(tok); text += tok
    for k in keys:
        m = re.search(r'"%s"\s*:\s*\{' % re.escape(k), text)
        if not m:
            continue
        seg = text[m.end(): m.end() + 150]
        m2 = re.search(r'"decision"\s*:\s*([01])', seg)
        if not m2:
            continue
        off = m.end() + m2.start(1)
        ti = next((i for i, (a, b) in enumerate(spans) if a <= off < b), None)
        if ti is None:
            continue
        probs = {"0": 0.0, "1": 0.0}
        for c in (lps[ti].get("top_logprobs") or []):
            s = c.get("token", "").strip()
            if s in probs:
                probs[s] += math.exp(c["logprob"])
        tot = probs["0"] + probs["1"]
        if tot > 0:
            out[k] = probs["1"] / tot
        elif lps[ti].get("token", "").strip() in ("0", "1"):   # fallback: only the sampled token is known
            p = math.exp(lps[ti]["logprob"]); out[k] = p if lps[ti]["token"].strip() == "1" else 1 - p
    return out


def parse_output(content, lps, keys):
    try:
        obj = json.loads(content); ok = isinstance(obj, dict)
    except Exception:
        obj, ok = {}, False
    dec, conf = {}, {}
    for k in keys:
        v = obj.get(k) if ok else None
        if isinstance(v, dict) and v.get("decision") in (0, 1, "0", "1"):
            dec[k] = int(v["decision"])
            try: conf[k] = float(min(max(float(v.get("confidence")), 0), 100))
            except Exception: conf[k] = None
        else:
            dec[k], conf[k], ok = 0, None, False
    return dict(dec=dec, conf=conf, p1=extract_p1(lps, keys), ok=ok)


def preflight():
    have = {m["name"] for m in requests.get(f"{OLLAMA_HOST}/api/tags", timeout=30).json().get("models", [])}
    for n in ACTIVE_MODELS:
        t = MODELS[n]; print(("OK      " if (t in have or t + ":latest" in have) else "MISSING ") + n, t)
    n = ACTIVE_MODELS[0]; keys = ["a", "b"]
    content, lps = ollama_chat(MODELS[n], SYSTEM, 'Return {"a":{"decision":1,"confidence":90},"b":{"decision":0,"confidence":80}}',
                               make_schema(keys), 0, 2)
    r = parse_output(content, lps, keys)
    print("sample output:", content[:150]); print("parsed:", r)
    print("logprobs available:", any(v is not None for v in r["p1"].values()))

if __name__ == "__main__":
    DATASETS = build_datasets()
    if MODE != "demo":
        preflight()

    # %% [markdown]
    # ## 5. Run the models (resumable, results stored in SQLite)
    # Order of work: model by model (avoids reloading 12B models), item by item (the long shared prompt prefix is cached by Ollama).

    # %%
    def fake_result(model, ds_name, prompt, item_id, run_idx, keys):
        """Simulated LLM (demo mode): mostly right, with systematic item-label errors that stay consistent across reruns."""
        g = DATASETS[ds_name]["gold"].loc[item_id]
        md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
        dec, conf, p1 = {}, {}, {}
        for k in keys:
            r0 = np.random.default_rng(md5(f"{model}|{ds_name}|{item_id}|{k}"))
            rare = 1.8 if g.mean() < 0.1 else 1.0
            wrong = r0.random() < (0.10 + 0.05 * (prompt == "names")) * rare
            base = 0.88 if g[k] else 0.05
            p = 1 - base if wrong else base
            rr = np.random.default_rng(md5(f"{model}|{ds_name}|{item_id}|{k}|{prompt}|{run_idx}"))
            pp = float(np.clip(p + rr.normal(0, 0.05), 0.001, 0.999))
            dec[k] = int(pp > 0.5) if run_idx == 0 else int(rr.random() < p)
            p1[k] = pp; conf[k] = float(round(100 * np.clip(max(pp, 1 - pp) - abs(rr.normal(0, 0.1)), 0.5, 1)))
        return dict(dec=dec, conf=conf, p1=p1, ok=True)


    def run_one(job):
        mname, dsn, prompt, item_id, run_idx = job
        ds = DATASETS[dsn]; keys = ds["labels"]
        try:
            if MODE == "demo":
                return job, fake_result(mname, dsn, prompt, item_id, run_idx, keys)
            system, user = build_messages(dsn, prompt, ds["texts"][item_id])
            err = None
            for attempt in range(3):
                try:
                    content, lps = ollama_chat(MODELS[mname], system, user, make_schema(keys), run_idx, len(keys)); break
                except Exception as e:
                    err = e; time.sleep(2 * (attempt + 1))
            else:
                raise err
            return job, parse_output(content, lps, keys)
        except Exception as e:
            return job, None


    def db_connect():
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        conn.execute("""CREATE TABLE IF NOT EXISTS runs(model TEXT, dataset TEXT, prompt TEXT, item_id TEXT, run_idx INT,
                        result TEXT, PRIMARY KEY(model,dataset,prompt,item_id,run_idx))""")
        return conn


    def run_all(models=ACTIVE_MODELS, prompts=PROMPTS, n_runs=N_RUNS, workers=WORKERS):
        conn = db_connect()
        done = set(conn.execute("SELECT model,dataset,prompt,item_id,run_idx FROM runs").fetchall())
        for m in models:
            jobs = [(m, dn, p, iid, r) for dn, ds in DATASETS.items() for p in prompts
                    for iid in ds["items"].item_id for r in range(0, n_runs + 1)]
            jobs = [j for j in jobs if j not in done]
            print(f"{m}: {len(jobs)} calls to do")
            if not jobs:
                continue
            failed, ex = 0, ThreadPoolExecutor(workers)
            try:
                futs = [ex.submit(run_one, j) for j in jobs]
                for n, f in enumerate(tqdm(as_completed(futs), total=len(futs), desc=m), 1):
                    job, res = f.result()
                    if res is None:
                        failed += 1; continue
                    conn.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?)", (*job, json.dumps(res)))
                    if n % 200 == 0:
                        conn.commit()
            except KeyboardInterrupt:
                ex.shutdown(wait=False, cancel_futures=True); conn.commit(); print("interrupted - rerun the cell to resume"); raise
            finally:
                conn.commit(); ex.shutdown(wait=True)
            print(f"{m}: done, failed calls: {failed} (rerun the cell to retry them)")
        conn.close()

    run_all()

    # %% [markdown]
    # ## 6. Decision-level table: majority vote, self-consistency and the other signals
    # All signals score the correctness of the **same final decision** (majority of the 5 reruns within a prompt).

    # %%
    GK = ["model", "dataset", "prompt", "item_id", "label"]
    SIGNALS = ["consistency", "logprob", "verbalised", "prompt_entropy", "cross_model", "label_prior", "random"]
    PROB_SIGNALS = ["logprob", "verbalised", "label_prior"]

    def load_runs():
        conn = db_connect()
        rows = conn.execute("SELECT model,dataset,prompt,item_id,run_idx,result FROM runs").fetchall(); conn.close()
        recs = []
        for m, d, p, i, r, res in rows:
            o = json.loads(res)
            for k, v in o["dec"].items():
                recs.append((m, d, p, i, r, k, v, o["conf"].get(k), o["p1"].get(k)))
        df = pd.DataFrame(recs, columns=["model", "dataset", "prompt", "item_id", "run_idx", "label", "dec", "conf", "p1"])
        for c in ("conf", "p1"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["role"] = df.item_id.str.split(":").str[0]
        return df

    runs = load_runs()
    print(runs.shape, runs.groupby(["model", "dataset"]).size().to_dict())

    def build_decisions(runs):
        s = runs[runs.run_idx > 0]
        g = s.groupby(GK).agg(n=("dec", "size"), votes=("dec", "sum"), p1_mean=("p1", "mean")).reset_index()
        g["pred"] = (2 * g.votes > g.n).astype(int)
        g["consistency"] = np.maximum(g.votes, g.n - g.votes) / g.n
        g["logprob"] = np.where(g.pred == 1, g.p1_mean, 1 - g.p1_mean)
        m = s.merge(g[GK + ["pred"]], on=GK)
        verb = (m[m.dec == m.pred].groupby(GK).conf.mean() / 100).rename("verbalised").reset_index()
        g = g.merge(verb, on=GK, how="left")
        gr = runs[runs.run_idx == 0][GK + ["dec", "p1"]].rename(columns={"dec": "greedy", "p1": "greedy_p1"})
        g = g.merge(gr, on=GK, how="left")
        gold = pd.concat([ds["gold"].reset_index().melt(id_vars="item_id", var_name="label", value_name="gold").assign(dataset=n)
                          for n, ds in DATASETS.items()])
        src = pd.concat([ds["items"][["item_id", "source", "role"]].assign(dataset=n) for n, ds in DATASETS.items()])
        g = g.merge(gold, on=["dataset", "item_id", "label"], how="left").merge(src, on=["dataset", "item_id"], how="left")
        g["correct"] = (g.pred == g.gold).astype(int)
        return g

    def add_signals(D, seed=SEED):
        k1 = ["model", "dataset", "item_id", "label"]            # across prompts (entropy)
        f = D.groupby(k1).pred.transform("mean")
        H = -(f * np.log2(f.clip(1e-12)) + (1 - f) * np.log2((1 - f).clip(1e-12)))
        D["prompt_entropy"] = 1 - H
        k2 = ["dataset", "prompt", "item_id", "label"]           # across models
        k = D.groupby(k2).pred.transform("size"); S = D.groupby(k2).pred.transform("sum")
        o1 = S - D.pred; o0 = (k - 1) - o1
        D["cross_model"] = np.where(k > 1, np.where(D.pred == 1, o1, o0) / np.maximum(k - 1, 1), np.nan)
        # label-specific correctness prior from calibration data (leave-one-out for calibration rows themselves)
        kp = ["model", "dataset", "prompt", "label", "pred"]
        cal = D[D.role == "calib"].groupby(kp).correct.agg(csum="sum", ccount="count").reset_index()
        D = D.merge(cal, on=kp, how="left")
        is_cal = D.role == "calib"
        s_ = D.csum.fillna(0) - np.where(is_cal, D.correct, 0); c_ = D.ccount.fillna(0) - np.where(is_cal, 1, 0)
        D["label_prior"] = (s_ + 1) / (c_ + 2)
        D["random"] = np.random.default_rng(seed).random(len(D))
        return D.drop(columns=["csum", "ccount"])

    D = add_signals(build_decisions(runs))
    AVAILABLE = [s for s in SIGNALS if D[s].notna().any()]
    print("signals available:", AVAILABLE)
    for s in AVAILABLE:
        D[s] = D[s].fillna(0.0)          # missing signal -> lowest confidence (such decisions are deferred first)
    E = D[D.role == "eval"].copy(); C = D[D.role == "calib"].copy()
    D.to_parquet(OUT_DIR / f"decisions_{MODE}.parquet")
    D.head()

    # %% [markdown]
    # ## 7. Annotation quality (macro / micro / per-label F1)

    # %%
    def mat(sub, labels, col):
        return sub.pivot(index="item_id", columns="label", values=col).reindex(columns=labels)

    def f1_per_label(pred, gold):
        pred, gold = pred.astype(bool), gold.astype(bool)
        tp = (pred & gold).sum(0); fp = (pred & ~gold).sum(0); fn = (~pred & gold).sum(0)
        den = 2 * tp + fp + fn
        return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)       # empty vs empty counts as perfect

    def macro_f1(pred, gold): return float(f1_per_label(pred, gold).mean())

    def micro_f1(pred, gold):
        pred, gold = pred.astype(bool), gold.astype(bool)
        tp = (pred & gold).sum(); fp = (pred & ~gold).sum(); fn = (~pred & gold).sum()
        return float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0

    def item_f1(pred, gold):
        pred, gold = pred.astype(bool), gold.astype(bool)
        tp = (pred & gold).sum(1); den = 2 * tp + (pred & ~gold).sum(1) + (~pred & gold).sum(1)
        return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)       # both sets empty -> 1

    CFG = ["model", "dataset", "prompt"]
    qrows, lrows = [], []
    for (m, d, p), sub in E.groupby(CFG):
        labels = DATASETS[d]["labels"]; P = mat(sub, labels, "pred").values; G = mat(sub, labels, "gold").values
        qrows.append(dict(model=m, dataset=d, prompt=p, macro_f1=macro_f1(P, G), micro_f1=micro_f1(P, G), n_items=len(P)))
        for l, f1, prev in zip(labels, f1_per_label(P, G), G.mean(0)):
            lrows.append(dict(model=m, dataset=d, prompt=p, label=l, f1=f1, prevalence=prev))
    quality = pd.DataFrame(qrows); label_f1 = pd.DataFrame(lrows)
    display(quality.round(3))

    # %% [markdown]
    # ## 8. Sampling variability within prompts and sensitivity across prompts

    # %%
    rows = []
    for (m, d, p), sub in runs[(runs.role == "eval") & (runs.run_idx > 0)].groupby(CFG):
        labels = DATASETS[d]["labels"]; mf = []
        for r, g in sub.groupby("run_idx"):
            P = g.pivot(index="item_id", columns="label", values="dec").reindex(columns=labels)
            G = DATASETS[d]["gold"].loc[P.index, labels]
            mf.append(macro_f1(P.values, G.values))
        sd = E[(E.model == m) & (E.dataset == d) & (E.prompt == p)]
        rows.append(dict(model=m, dataset=d, prompt=p, run_macro_f1_mean=np.mean(mf), run_macro_f1_sd=np.std(mf),
                         share_unanimous=(sd.consistency == 1).mean(), mean_consistency=sd.consistency.mean()))
    display(pd.DataFrame(rows).round(3))

    krows = []
    for (m, d), sub in E.groupby(["model", "dataset"]):
        w = sub.pivot_table(index=["item_id", "label"], columns="prompt", values="pred")
        for i, a in enumerate(PROMPTS):
            for b in PROMPTS[i + 1:]:
                if a in w and b in w:
                    krows.append(dict(model=m, dataset=d, pair=f"{a} vs {b}", kappa=cohen_kappa_score(w[a], w[b]),
                                      agreement=(w[a] == w[b]).mean()))
    display(pd.DataFrame(krows).round(3))

    # %% [markdown]
    # ## 9. Does the signal predict correctness? AUROC, Spearman, AURC, ECE (with source-clustered bootstrap CIs)

    # %%
    def fast_auc(y, s):
        n1 = int(y.sum()); n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            return np.nan
        r = rankdata(s)
        return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    def aurc(err_correct, s, reps=3, seed=0):
        """Area under the risk-coverage curve; ties are broken at random (expected value over `reps` shuffles)."""
        rng = np.random.default_rng(seed); out = []
        for _ in range(reps):
            order = np.lexsort((rng.random(len(s)), -s))
            wrong = 1 - err_correct[order]
            out.append(np.mean(np.cumsum(wrong) / np.arange(1, len(wrong) + 1)))
        return float(np.mean(out))

    def ece(correct, p, bins=10):
        b = np.minimum((np.clip(p, 0, 1) * bins).astype(int), bins - 1); e = 0.0
        for i in range(bins):
            m = b == i
            if m.any():
                e += m.mean() * abs(correct[m].mean() - p[m].mean())
        return float(e)

    def clustered_bootstrap(sources, stat_fn, B, seed=0):
        uniq, inv = np.unique(sources, return_inverse=True)
        idx = [np.where(inv == i)[0] for i in range(len(uniq))]
        rng = np.random.default_rng(seed); vals = {}
        for _ in range(B):
            ii = np.concatenate([idx[j] for j in rng.integers(0, len(uniq), len(uniq))])
            for k, v in stat_fn(ii).items():
                if v is not None and not np.isnan(v):
                    vals.setdefault(k, []).append(v)
        return {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in vals.items()}

    auc_rows, spear_rows = [], []
    for (m, d, p), sub in tqdm(list(E.groupby(CFG)), desc="signal vs correctness"):
        y = sub.correct.values; src = sub.source.values; vals = {s: sub[s].values for s in AVAILABLE}
        def stat(ii):
            out = {}
            for s in AVAILABLE:
                out[f"auroc|{s}"] = fast_auc(y[ii], vals[s][ii])
                out[f"aurc|{s}"] = aurc(y[ii], vals[s][ii], reps=1)
            return out
        ci = clustered_bootstrap(src, stat, BOOT_B, seed=SEED)
        for s in AVAILABLE:
            pos = sub.pred.values == 1
            row = dict(model=m, dataset=d, prompt=p, signal=s, auroc=fast_auc(y, vals[s]),
                       auroc_ci=ci.get(f"auroc|{s}"), auroc_pred_pos=fast_auc(y[pos], vals[s][pos]),
                       auroc_pred_neg=fast_auc(y[~pos], vals[s][~pos]),
                       aurc=aurc(y, vals[s]), aurc_ci=ci.get(f"aurc|{s}"),
                       base_error=1 - y.mean())
            if s in PROB_SIGNALS:
                row["ece"] = ece(y, vals[s])
            auc_rows.append(row)
        # item-level consistency vs item-level F1
        labels = DATASETS[d]["labels"]; P = mat(sub, labels, "pred"); G = mat(sub, labels, "gold").values
        cons = mat(sub, labels, "consistency").mean(1).values; f1i = item_f1(P.values, G)
        isrc = sub.drop_duplicates("item_id").set_index("item_id").loc[P.index, "source"].values
        rho, pv = spearmanr(cons, f1i)
        sp_ci = clustered_bootstrap(isrc, lambda ii: {"rho": spearmanr(cons[ii], f1i[ii])[0]}, BOOT_B, seed=SEED)
        spear_rows.append(dict(model=m, dataset=d, prompt=p, rho=rho, p_value=pv, rho_ci=sp_ci.get("rho")))
    auc = pd.DataFrame(auc_rows); spear = pd.DataFrame(spear_rows)
    auc.to_csv(OUT_DIR / f"auroc_{MODE}.csv", index=False); spear.to_csv(OUT_DIR / f"spearman_{MODE}.csv", index=False)

    print("AUROC of each signal for predicting decision correctness (primary prompt):")
    display(auc[auc.prompt == PRIMARY_PROMPT].pivot_table(index=["dataset", "model"], columns="signal", values="auroc")[AVAILABLE].round(3))
    print("Spearman: item-level mean consistency vs item-level F1:")
    display(spear.round(3))
    print("AURC (lower is better; 'random' is the baseline):")
    display(auc[auc.prompt == PRIMARY_PROMPT].pivot_table(index=["dataset", "model"], columns="signal", values="aurc")[AVAILABLE].round(3))
    print("ECE for probability-like signals:")
    display(auc[auc.prompt == PRIMARY_PROMPT].pivot_table(index=["dataset", "model"], columns="signal", values="ece").round(3))
    print("Full table with CIs:")
    display(auc[auc.prompt == PRIMARY_PROMPT][["model", "dataset", "signal", "auroc", "auroc_ci", "aurc", "aurc_ci"]].round(3))

    # %% [markdown]
    # ### AUROC per label (rare labels are the interesting part)

    # %%
    lab_rows = []
    for (m, d, p, l), sub in E[E.prompt == PRIMARY_PROMPT].groupby(["model", "dataset", "prompt", "label"]):
        y = sub.correct.values
        row = dict(model=m, dataset=d, label=l, n_gold_pos=int(sub.gold.sum()), n_pred_pos=int(sub.pred.sum()),
                   accuracy=y.mean())
        for s in AVAILABLE:
            row[f"auroc_{s}"] = fast_auc(y, sub[s].values)
        lab_rows.append(row)
    label_auc = pd.DataFrame(lab_rows)
    label_auc.to_csv(OUT_DIR / f"auroc_per_label_{MODE}.csv", index=False)
    display(label_auc.sort_values(["dataset", "model", "n_gold_pos"]).round(3))

    # %% [markdown]
    # ## 10. Accepted decisions: errors among accepted positives vs negatives (class-imbalance effects)
    # "Accepted" = unanimous across the 5 reruns (consistency = 1.0).

    # %%
    rows = []
    for (m, d, p), sub in E.groupby(CFG):
        acc = sub[sub.consistency == 1.0]
        for name, part in (("all", acc), ("pred=1", acc[acc.pred == 1]), ("pred=0", acc[acc.pred == 0])):
            rows.append(dict(model=m, dataset=d, prompt=p, subset=name, accepted=len(part), coverage=len(part) / len(sub),
                             error_rate=1 - part.correct.mean() if len(part) else np.nan))
        rows.append(dict(model=m, dataset=d, prompt=p, subset="non-unanimous", accepted=len(sub) - len(acc),
                         coverage=1 - len(acc) / len(sub), error_rate=1 - sub[sub.consistency < 1].correct.mean()))
    accepted_err = pd.DataFrame(rows)
    display(accepted_err[accepted_err.prompt == PRIMARY_PROMPT].pivot_table(
        index=["dataset", "model"], columns="subset", values=["error_rate", "accepted"]).round(3))

    # %% [markdown]
    # ## 11. Routing: quality vs human workload
    # Accepted (confidence >= threshold) model decisions are kept, deferred decisions are replaced with gold (ideal correction).
    # - decision coverage = share of accepted decisions;
    # - review workload = share of items with at least one deferred label.
    # Thresholds are chosen **on calibration data** (lowest-workload threshold whose hybrid macro-F1 reaches `TARGET_MACRO_F1`)
    # and then applied unchanged to the held-out evaluation set.

    # %%
    def hybrid_at(pred, gold, sig, t):
        acc = sig >= t
        dec = np.where(acc, pred, gold)
        return dict(threshold=t, coverage=acc.mean(), review_share=(~acc).any(1).mean(), macro_f1=macro_f1(dec, gold))

    def routing_curve(pred, gold, sig, n_thr=101):
        qs = np.unique(np.quantile(sig, np.linspace(0, 1, n_thr)))
        thr = np.append(qs, np.nextafter(qs.max(), np.inf))     # last threshold defers everything
        return pd.DataFrame([hybrid_at(pred, gold, sig, t) for t in thr])

    curves, ops = [], []
    for (m, d, p), sub in E.groupby(CFG):
        labels = DATASETS[d]["labels"]; sub_c = C[(C.model == m) & (C.dataset == d) & (C.prompt == p)]
        Pe, Ge = mat(sub, labels, "pred").values, mat(sub, labels, "gold").values
        Pc, Gc = mat(sub_c, labels, "pred").values, mat(sub_c, labels, "gold").values
        base = macro_f1(Pe, Ge)
        for s in AVAILABLE:
            ce = routing_curve(Pe, Ge, mat(sub, labels, s).values).assign(model=m, dataset=d, prompt=p, signal=s, split="eval")
            curves.append(ce)
            Sc, Se = mat(sub_c, labels, s).values, mat(sub, labels, s).values
            cc = routing_curve(Pc, Gc, Sc)
            feas = cc[cc.macro_f1 >= TARGET_MACRO_F1]
            t_star = feas.loc[feas.coverage.idxmax(), "threshold"] if len(feas) else cc.threshold.max()
            r = hybrid_at(Pe, Ge, Se, t_star)
            ops.append(dict(model=m, dataset=d, prompt=p, signal=s, threshold=t_star, no_routing_macro_f1=base,
                            eval_macro_f1=r["macro_f1"], eval_coverage=r["coverage"], eval_review_share=r["review_share"],
                            calib_macro_f1=hybrid_at(Pc, Gc, Sc, t_star)["macro_f1"]))
    curves = pd.concat(curves, ignore_index=True); ops = pd.DataFrame(ops)
    curves.to_csv(OUT_DIR / f"routing_curves_{MODE}.csv", index=False); ops.to_csv(OUT_DIR / f"operating_points_{MODE}.csv", index=False)
    print(f"Operating points (threshold chosen on calibration data for hybrid macro-F1 >= {TARGET_MACRO_F1}):")
    display(ops[ops.prompt == PRIMARY_PROMPT].pivot_table(index=["dataset", "model"], columns="signal", values="eval_review_share")[AVAILABLE].round(3))
    print("... and the hybrid macro-F1 actually reached on the held-out set:")
    display(ops[ops.prompt == PRIMARY_PROMPT].pivot_table(index=["dataset", "model"], columns="signal", values="eval_macro_f1")[AVAILABLE].round(3))

    # %%
    for d in DATASETS:
        mods = [m for m in ACTIVE_MODELS if m in curves.model.unique()]
        fig, axes = plt.subplots(1, len(mods), figsize=(5 * len(mods), 4), squeeze=False, sharey=True)
        for ax, m in zip(axes[0], mods):
            for s in AVAILABLE:
                c = curves[(curves.model == m) & (curves.dataset == d) & (curves.prompt == PRIMARY_PROMPT) & (curves.signal == s)]
                c = c.sort_values("review_share")
                ax.plot(c.review_share, c.macro_f1, label=s, ls="--" if s == "random" else "-", color="grey" if s == "random" else None)
            ax.set_title(f"{d} / {m}"); ax.set_xlabel("review workload (share of items with a deferred label)")
            ax.axhline(TARGET_MACRO_F1, color="k", lw=0.5, ls=":")
        axes[0][0].set_ylabel("hybrid macro-F1"); axes[0][-1].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(OUT_DIR / f"routing_{d}_{MODE}.png", dpi=150); plt.show()

    # %% [markdown]
    # ## 12. Summary tables for the report

    # %%
    summary = (quality.merge(spear[CFG + ["rho"]], on=CFG)
               .merge(auc[auc.signal == "consistency"][CFG + ["auroc", "aurc"]].rename(columns={"auroc": "auroc_consistency", "aurc": "aurc_consistency"}), on=CFG))
    summary.to_csv(OUT_DIR / f"summary_{MODE}.csv", index=False)
    display(summary.round(3))
    print("Everything is saved in", OUT_DIR.resolve())
