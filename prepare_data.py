"""Step 1: convert every downloaded dataset into a clean CSV in data/processed/.

    python prepare_data.py

Reads the paths from config.py. Datasets that are missing are skipped.
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config
from data_loaders import (finalize, load_ahaitd, load_defactify, load_hc3,
                          load_text_folders)


def _sample_per_label(df, n, seed=config.SEED):
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts)


def polarity_check(frames):
    """AH&AITD's label encoding is not documented here. Train a quick model on
    the other datasets and see whether it ranks AH&AITD correctly; an AUC far
    below 0.5 means the 0/1 labels are probably reversed."""
    if "ahaitd" not in frames:
        return
    refs = [frames[k] for k in ("hc3", "defactify") if k in frames]
    if not refs:
        return
    ref = pd.concat(refs)
    ah = frames["ahaitd"]
    if ref["label"].nunique() < 2 or ah["label"].nunique() < 2:
        return
    ref, ah = _sample_per_label(ref, 4000), _sample_per_label(ah, 2000)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=500).fit(vec.fit_transform(ref["text"]), ref["label"])
    auc = roc_auc_score(ah["label"], clf.predict_proba(vec.transform(ah["text"]))[:, 1])
    print(f"\nAH&AITD label polarity check (AUC of a quick model trained on other data): {auc:.2f}")
    if auc < 0.40:
        print("  >>> Labels look REVERSED. Set AHAITD_FLIP_LABELS = True in config.py and rerun.")
    elif auc > 0.60:
        print("  Labels look correct.")
    else:
        print("  Inconclusive (different domain). Check the printed sample texts above to be sure.")


def main():
    Path(config.PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

    jobs = [
        ("hc3", "HC3", config.HC3_PATH, load_hc3, config.HC3_CSV),
        ("defactify", "Defactify", config.DEFACTIFY_PATH, load_defactify, config.DEFACTIFY_CSV),
        ("ahaitd", "AH&AITD", config.AHAITD_PATH, load_ahaitd, config.AHAITD_CSV),
        ("modern", "Your training texts", config.MODERN_TRAIN_DIR,
         lambda p: load_text_folders(p, "modern"), config.MODERN_CSV),
        ("realworld", "Real-world TEST texts", config.REALWORLD_TEST_DIR,
         lambda p: load_text_folders(p, "realworld"), config.REALWORLD_CSV),
    ]

    frames = {}
    for key, name, path, loader, out_csv in jobs:
        print(f"\n=== {name} ===")
        if not path or not Path(path).exists():
            print(f"  path not set or not found ({path}) -> skipped")
            continue
        df = loader(path)
        if df is None or len(df) == 0:
            print("  no usable data found -> skipped")
            continue
        df = finalize(df)
        df.to_csv(out_csv, index=False)
        frames[key] = df
        print(f"  saved {len(df)} rows -> {out_csv}")
        print(df.groupby(["generator", "label"]).size().to_string())

    train_keys = [k for k in frames if k != "realworld"]
    if not train_keys:
        raise SystemExit(
            "\nNo training data was prepared. Put the downloaded dataset files in the folders "
            "listed in config.py (or edit the paths) and run again.")

    polarity_check(frames)
    total = sum(len(frames[k]) for k in train_keys)
    print(f"\nPrepared {total} training rows from: {', '.join(train_keys)}")
    print("Next: python train_model.py")


if __name__ == "__main__":
    main()
