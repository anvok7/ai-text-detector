"""Loaders that turn each downloaded dataset into one common schema:

    text, label (0 = human, 1 = AI), source, generator, group

`group` keeps texts that belong together (same question / same article) in the
same side of the train/test split, so test scores are not inflated by leakage.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config

SCHEMA = ["text", "label", "source", "generator", "group"]
TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".jsonl"}

_rng = np.random.default_rng(config.SEED)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


# --------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------
def list_data_files(path):
    p = Path(path)
    if not p.exists():
        return []
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in TABLE_SUFFIXES)


def read_table(path: Path) -> pd.DataFrame:
    s = path.suffix.lower()
    if s in {".csv", ".tsv"}:
        sep = "\t" if s == ".tsv" else ","
        try:
            return pd.read_csv(path, sep=sep)
        except UnicodeDecodeError:
            return pd.read_csv(path, sep=sep, encoding="latin-1")
    if s in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if s == ".parquet":
        return pd.read_parquet(path)
    if s == ".jsonl":
        return pd.read_json(path, lines=True)
    if s == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    raise ValueError(f"Unsupported file type: {path}")


def random_excerpt(text: str) -> str:
    """Cut long texts to a random length so the model sees many lengths and
    TF-IDF stays fast. The same rule is applied to human and AI text."""
    if len(text) <= config.MIN_CHARS:
        return text
    limit = int(_rng.integers(config.MIN_CHARS, config.MAX_CHARS + 1))
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sp = cut.rfind(" ")
    return cut[:sp] if sp > config.MIN_CHARS // 2 else cut


def _mostly_english(text: str) -> bool:
    head = text[:2000]
    return len(_CJK.findall(head)) / max(len(head), 1) < 0.05


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Common cleanup applied to every dataset."""
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip().str.slice(0, config.MAX_CHARS * 3)
    df["text"] = df["text"].map(random_excerpt)
    df = df[df["text"].str.split().str.len() >= config.MIN_WORDS]
    df = df[df["text"].map(_mostly_english)]
    df = df.drop_duplicates(subset="text")
    df["label"] = df["label"].astype(int)
    return df[SCHEMA].reset_index(drop=True)


def cap_by(df: pd.DataFrame, column: str, cap, caps_override=None) -> pd.DataFrame:
    """Keep at most `cap` rows for each value of `column`."""
    parts = []
    for key, g in df.groupby(column):
        c = (caps_override or {}).get(key, cap)
        parts.append(g if c is None else g.sample(min(len(g), c), random_state=config.SEED))
    return pd.concat(parts) if parts else df


def _find_col(columns, candidates, override=None):
    if override:
        if override not in columns:
            raise SystemExit(f"Column '{override}' not found. Available columns: {list(columns)}")
        return override
    lower = {str(c).lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


# --------------------------------------------------------------------------
# HC3
# --------------------------------------------------------------------------
def _as_list(x):
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    if isinstance(x, str):
        s = x.strip()
        if s.startswith("["):
            try:
                return [str(i) for i in json.loads(s)]
            except Exception:
                pass
        return [x]
    if hasattr(x, "tolist"):
        x = x.tolist()
    try:
        return [str(i) for i in x]
    except TypeError:
        return [str(x)]


def load_hc3(path):
    files = list_data_files(path)
    files = [f for f in files if not re.search(r"(^|[_\-])zh|chinese", f.stem.lower())]
    only_all = [f for f in files if f.stem.lower() == "all"]
    files = only_all or files
    if not files:
        return None

    rows = []
    for f in files:
        d = read_table(f)
        cols = {str(c).lower(): c for c in d.columns}
        print(f"  [hc3] {f.name}: {len(d)} rows, columns {list(d.columns)}")

        if "human_answers" in cols and "chatgpt_answers" in cols:
            for i, rec in enumerate(d.to_dict("records")):
                src = str(rec.get(cols.get("source", ""), "unknown"))
                gid = f"hc3:{f.stem}:{rec.get(cols['id'], i) if 'id' in cols else i}"
                for a in _as_list(rec[cols["human_answers"]]):
                    rows.append((a, 0, f"hc3_{src}", "human", gid))
                for a in _as_list(rec[cols["chatgpt_answers"]]):
                    rows.append((a, 1, f"hc3_{src}", "chatgpt-3.5", gid))

        elif "text" in cols and "label" in cols:
            print("  [hc3] WARNING: processed CSV has no question ids, so answers to the same "
                  "question can land in both train and test (optimistic scores). "
                  "Prefer the raw HC3 file with human_answers / chatgpt_answers.")
            for i, rec in enumerate(d.to_dict("records")):
                lab = int(rec[cols["label"]])
                src = str(rec.get(cols["source"], "unknown")) if "source" in cols else "unknown"
                rows.append((rec[cols["text"]], lab, f"hc3_{src}",
                             "chatgpt-3.5" if lab == 1 else "human", f"hc3:{f.stem}:{i}"))
        else:
            print(f"  [hc3] skipping {f.name}: no human_answers/chatgpt_answers or text/label columns")

    if not rows:
        return None
    df = pd.DataFrame(rows, columns=SCHEMA)
    df = df[df["text"].astype(str).str.strip().str.len() > 0]
    return cap_by(df, "label", config.HC3_MAX_PER_CLASS)


# --------------------------------------------------------------------------
# Defactify
# --------------------------------------------------------------------------
_NYT_BOILERPLATE = [
    r"^\s*Supported by\s+",
    r"^\s*new video loaded:\s*",
    r"Site Search Navigation Site Navigation Site Mobile Navigation",
]
_ERROR_ROWS = r"Error communicating with OpenAI|HTTPSConnectionPool|NameResolutionError|Max retries exceeded"


def _strip_nyt(text) -> str:
    if not isinstance(text, str):
        return ""
    for pat in _NYT_BOILERPLATE:
        text = re.sub(pat, " ", text, flags=re.I)
    return text


def load_defactify(path):
    files = list_data_files(path)
    frames = []
    for f in files:
        d = read_table(f)
        cmap = {str(c).lower(): c for c in d.columns}
        if not all(k in cmap for k in ("text", "label_a", "label_b")):
            print(f"  [defactify] skipping {f.name}: columns {list(d.columns)} (need Text, Label_A, Label_B)")
            continue
        d = d.rename(columns={cmap["text"]: "text", cmap["label_a"]: "label", cmap["label_b"]: "label_b"})
        d["label"] = d["label"].astype(int)
        is_human = d["label_b"].astype(str).str.lower().str.startswith("human")
        d["generator"] = np.where(is_human, "human", d["label_b"].astype(str))

        mismatch = int(((d["label"] == 1) == is_human).sum())
        if mismatch:
            print(f"  [defactify] WARNING {f.name}: {mismatch} rows where Label_A and Label_B disagree")

        # One article = 1 human row followed by its AI rewrites; start a new
        # group at every human row so all versions of an article stay together.
        article = is_human.cumsum()
        sizes = article.map(article.value_counts())
        share = float((sizes == 7).mean())
        if share < 0.8:
            print(f"  [defactify] NOTE {f.name}: rows are shuffled ({share:.0%} in 7-row groups), so articles "
                  f"cannot be grouped -> skipped on purpose. This is normal for the validation/test files; "
                  f"the train split alone is enough.")
            continue
        d["group"] = f"defactify:{f.stem}:" + article.astype(str)
        frames.append(d)
        print(f"  [defactify] {f.name}: {len(d)} rows, article grouping OK")

    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)

    n_empty = int(d["text"].isna().sum())
    if n_empty:
        print(f"  [defactify] dropping {n_empty} rows with empty text")
        d = d.dropna(subset=["text"])

    # Some Defactify texts are hundreds of thousands of characters long. Cut them
    # first (we only ever use the first few thousand characters) to save memory.
    d["text"] = d["text"].astype(str).str.slice(0, config.MAX_CHARS * 3)

    bad = d["text"].str.contains(_ERROR_ROWS, regex=True, na=False)
    print(f"  [defactify] dropping {int(bad.sum())} rows that are API error messages")
    d = d[~bad].copy()
    d["source"] = "defactify"

    caps = {"human": config.DEFACTIFY_MAX_HUMAN}
    d = cap_by(d, "generator", config.DEFACTIFY_MAX_PER_AI_GENERATOR, caps).reset_index(drop=True)

    # Strip NYT boilerplate from human rows (rebuild the column from a plain list)
    cleaned = [_strip_nyt(t) if lab == 0 else t for t, lab in zip(d["text"].tolist(), d["label"].tolist())]
    d["text"] = pd.Series(cleaned, index=d.index, dtype="object")
    return d[SCHEMA]


# --------------------------------------------------------------------------
# AH&AITD
# --------------------------------------------------------------------------
_TEXT_CANDS = ["text", "content", "sentence", "essay", "generated_text", "article", "passage"]
_LABEL_CANDS = ["label", "generated", "class", "target", "is_ai", "ai_generated", "labels"]
_SOURCE_CANDS = ["source", "model", "generator", "category", "domain", "type", "origin"]
_HUMAN_WORDS = ["human", "open web", "openweb", "blog", "web text", "webtext", "q&a", "news",
                "opinion", "abstract", "scientific", "reddit", "original", "real"]
_AI_WORDS = ["gpt", "generated", "machine", "llm", "bard", "gemini", "opt", "flan", "paraphras",
             "davinci", "claude", "llama", "chatgpt", "t5"]


def _parse_label(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
        return int(v)
    s = str(v).strip().lower()
    if s in {"0", "1"}:
        return int(s)
    if any(w in s for w in _HUMAN_WORDS):
        return 0
    if re.search(r"\bai\b", s) or any(w in s for w in _AI_WORDS):
        return 1
    return np.nan


def load_ahaitd(path):
    files = list_data_files(path)
    frames = []
    for f in files:
        d = read_table(f)
        print(f"  [ahaitd] {f.name}: {len(d)} rows, columns {list(d.columns)}")
        tcol = _find_col(d.columns, _TEXT_CANDS, config.AHAITD_TEXT_COL)
        lcol = _find_col(d.columns, _LABEL_CANDS, config.AHAITD_LABEL_COL)
        scol = _find_col(d.columns, _SOURCE_CANDS, config.AHAITD_SOURCE_COL)
        if tcol is None or (lcol is None and scol is None):
            print(f"  [ahaitd] skipping {f.name}: set AHAITD_TEXT_COL / AHAITD_LABEL_COL in config.py")
            continue
        print(f"  [ahaitd] using text='{tcol}' label='{lcol}' source='{scol}'")

        out = pd.DataFrame({"text": d[tcol]})
        out["label"] = d[lcol].map(_parse_label) if lcol is not None else d[scol].map(_parse_label)
        if config.AHAITD_FLIP_LABELS:
            out["label"] = 1 - out["label"]
        raw_src = d[scol].astype(str).str.strip() if scol is not None else pd.Series("ahaitd_ai", index=d.index)
        out["generator"] = np.where(out["label"] == 0, "human", raw_src)
        out["source"] = "ahaitd"
        out["group"] = f"ahaitd:{f.stem}:" + d.index.astype(str)
        frames.append(out)

    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    unparsed = int(d["label"].isna().sum())
    if unparsed:
        print(f"  [ahaitd] dropping {unparsed} rows with unrecognized labels")
    d = d.dropna(subset=["label"])
    d["label"] = d["label"].astype(int)

    for kw in config.AHAITD_EXCLUDE_GENERATORS:
        m = d["generator"].str.lower().str.contains(kw.lower(), regex=False)
        print(f"  [ahaitd] excluding {int(m.sum())} rows matching '{kw}'")
        d = d[~m]

    if config.AHAITD_MAX_ROWS and len(d) > config.AHAITD_MAX_ROWS:
        d = d.sample(config.AHAITD_MAX_ROWS, random_state=config.SEED)

    for lab, name in [(0, "HUMAN (label 0)"), (1, "AI (label 1)")]:
        print(f"  [ahaitd] sample {name}:")
        for t in d.loc[d["label"] == lab, "text"].head(3):
            print("      -", str(t)[:140].replace("\n", " "))
    return d[SCHEMA]


# --------------------------------------------------------------------------
# Your own .txt files
# --------------------------------------------------------------------------
def _chunks(text: str, target_words=150, min_words=None):
    min_words = min_words or config.MIN_WORDS
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    buf, count = [], 0
    for p in paras:
        buf.append(p)
        count += len(p.split())
        if count >= target_words:
            yield "\n\n".join(buf)
            buf, count = [], 0
    if buf and count >= min_words:
        yield "\n\n".join(buf)


def load_text_folders(root, source_name):
    """root/human/*.txt and root/ai/<generator>/*.txt"""
    root = Path(root)
    if not root.exists():
        return None
    rows = []

    def add(folder, label, generator):
        for f in sorted(folder.glob("*.txt")):
            text = f.read_text(encoding="utf-8", errors="ignore").strip()
            for piece in _chunks(text):
                rows.append((piece, label, source_name, generator, f"{source_name}:{generator}:{f.stem}"))

    if (root / "human").exists():
        add(root / "human", 0, "human")
    if (root / "ai").exists():
        for gen_dir in sorted((root / "ai").iterdir()):
            if gen_dir.is_dir():
                add(gen_dir, 1, gen_dir.name)
    return pd.DataFrame(rows, columns=SCHEMA) if rows else None