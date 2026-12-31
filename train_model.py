"""Step 2: train and evaluate the detector.

    python train_model.py

Evaluation done here (all reported in results/metrics.json):
  * group split   - texts about the same question/article never cross train/test
  * per-source    - how well each dataset is handled
  * real-world    - YOUR own never-trained-on texts (data/realworld), if present
  * unseen-generator test - train without one AI model, then test on it
Finally the model is retrained on ALL data and saved.
"""
import datetime
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import StyleFeatures, TextNormalizer, clean_text, clean_text_lower


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_training_data() -> pd.DataFrame:
    frames = []
    for path in config.TRAIN_CSVS:
        if os.path.exists(path):
            d = pd.read_csv(path)
            frames.append(d)
            print(f"Loaded {path}: {len(d)} rows")
    if not frames:
        sys.exit("No processed data found. Run `python prepare_data.py` first.")
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset="text")
    df["label"] = df["label"].astype(int)
    df["source"] = df["source"].fillna("unknown")
    df["generator"] = df["generator"].fillna("unknown")
    df["group"] = df["group"].fillna(pd.Series(df.index.astype(str), index=df.index))
    return df.reset_index(drop=True)


def source_weights(df: pd.DataFrame) -> np.ndarray:
    """Weight each (source, label) cell by 1/sqrt(size) so a huge dataset does
    not drown out the smaller ones."""
    counts = df.groupby(["source", "label"])["text"].transform("size").to_numpy()
    w = 1.0 / np.sqrt(counts)
    return w / w.mean()


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def build_pipeline() -> Pipeline:
    parts = [
        ("word", TfidfVectorizer(
            preprocessor=clean_text_lower, ngram_range=(1, 2), min_df=3, max_df=0.9,
            max_features=config.WORD_MAX_FEATURES, sublinear_tf=True)),  # stop words are kept on purpose
    ]
    if config.USE_CHAR_TFIDF:
        parts.append(("char", TfidfVectorizer(
            preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5), min_df=5,
            max_features=config.CHAR_MAX_FEATURES, sublinear_tf=True)))
    parts.append(("style", Pipeline([("f", StyleFeatures()), ("scale", StandardScaler())])))

    return Pipeline([
        ("normalize", TextNormalizer(flatten=config.FLATTEN_FORMATTING)),
        ("features", FeatureUnion(parts, n_jobs=config.N_JOBS)),
        ("clf", LogisticRegression(C=config.LR_C, max_iter=2000, class_weight="balanced")),
    ])


def fit(df: pd.DataFrame) -> Pipeline:
    pipe = build_pipeline()
    pipe.fit(df["text"], df["label"], clf__sample_weight=source_weights(df))
    return pipe


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def score(pipe, df: pd.DataFrame) -> dict:
    y = df["label"].to_numpy()
    proba = pipe.predict_proba(df["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    out = {"n": int(len(df)), "accuracy": float(accuracy_score(y, pred))}
    out["human_acc"] = float((pred[y == 0] == 0).mean()) if (y == 0).any() else None
    out["ai_recall"] = float((pred[y == 1] == 1).mean()) if (y == 1).any() else None
    if len(set(y)) == 2:
        out["f1"] = float(f1_score(y, pred))
        out["roc_auc"] = float(roc_auc_score(y, proba))
    return out


def show(name: str, s: dict):
    fmt = lambda v: "  n/a " if v is None else f"{v:.3f}"
    print(f"  {name:<34} n={s['n']:<6} acc={fmt(s['accuracy'])} human_acc={fmt(s.get('human_acc'))} "
          f"ai_recall={fmt(s.get('ai_recall'))} auc={fmt(s.get('roc_auc'))}")


def pick_logo_generators(df: pd.DataFrame):
    if isinstance(config.LOGO_GENERATORS, (list, tuple)):
        return list(config.LOGO_GENERATORS)
    ai = df[df["label"] == 1]
    counts = ai.groupby(["source", "generator"]).size().reset_index(name="n")
    picks = counts.sort_values("n", ascending=False).groupby("source").head(1)["generator"].tolist()
    return list(dict.fromkeys(picks))   # unique, keep order


def save_confusion_matrix(y_true, y_pred):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, display_labels=["Human", "AI"], ax=ax, colorbar=False)
        ax.set_title("AI Text Detector - Confusion Matrix (held-out test)")
        fig.tight_layout()
        fig.savefig(config.CONFUSION_MATRIX_PATH, dpi=200)
        plt.close(fig)
    except Exception as e:  # plotting is optional
        print(f"(confusion matrix not saved: {e})")


# --------------------------------------------------------------------------
def main():
    df = load_training_data()
    print(f"\nTotal training rows: {len(df)}")
    print(df.groupby(["source", "generator", "label"]).size().to_string(), "\n")
    if df["label"].nunique() < 2:
        sys.exit("Need both human (0) and AI (1) rows to train.")

    os.makedirs("models", exist_ok=True)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    # 1) group split
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=config.SEED)
    tr, te = next(gss.split(df, df["label"], groups=df["group"]))
    train, test = df.iloc[tr], df.iloc[te]
    print(f"Train rows: {len(train)}   Test rows: {len(test)}")

    results = {}
    print("\nTraining evaluation model...")
    pipe = fit(train)

    print("\nHeld-out test (group split):")
    results["overall"] = score(pipe, test)
    show("ALL", results["overall"])
    for src, part in test.groupby("source"):
        results[f"source:{src}"] = score(pipe, part)
        show(f"source={src}", results[f"source:{src}"])
    pred = pipe.predict(test["text"])
    print("\n" + classification_report(test["label"], pred, target_names=["Human", "AI"], zero_division=0))
    save_confusion_matrix(test["label"], pred)

    # 2) real-world holdout
    if os.path.exists(config.REALWORLD_CSV):
        hold = pd.read_csv(config.REALWORLD_CSV)
        print("Real-world holdout (your own texts, never trained on):")
        results["realworld"] = score(pipe, hold)
        show("REALWORLD", results["realworld"])
        for gen, part in hold.groupby("generator"):
            results[f"realworld:{gen}"] = score(pipe, part)
            show(f"realworld generator={gen}", results[f"realworld:{gen}"])
    else:
        print("(No real-world holdout found. See README: add texts to data/realworld/ for an honest check.)")

    # 3) unseen-generator test
    if config.RUN_LOGO:
        gens = [g for g in pick_logo_generators(df) if g in set(df["generator"])]
        print(f"\nUnseen-generator test (train WITHOUT the generator, test on it): {gens}")
        for g in gens:
            sub_train = train[train["generator"] != g]
            sub_test = test[test["generator"].isin([g, "human"])]
            if (sub_test["generator"] == g).sum() < 20 or sub_train["label"].nunique() < 2:
                print(f"  skipping {g}: too few test samples")
                continue
            m = fit(sub_train)
            results[f"unseen:{g}"] = score(m, sub_test)
            show(f"unseen generator={g}", results[f"unseen:{g}"])

    # 4) final model on all data
    print("\nTraining final model on all data...")
    final = fit(df)
    joblib.dump(final, config.MODEL_PATH, compress=3)

    with open(config.METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    card = {
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "training_rows": int(len(df)),
        "rows_by_source": {k: int(v) for k, v in df["source"].value_counts().items()},
        "ai_generators": sorted(df.loc[df["label"] == 1, "generator"].unique().tolist()),
        "flatten_formatting": config.FLATTEN_FORMATTING,
        "heldout_accuracy": results["overall"]["accuracy"],
        "heldout_auc": results["overall"].get("roc_auc"),
        "realworld_accuracy": results.get("realworld", {}).get("accuracy"),
        "thresholds": {"ai_high": config.AI_THRESHOLD_HIGH, "ai_low": config.AI_THRESHOLD_LOW},
    }
    with open(config.MODEL_CARD_PATH, "w") as f:
        json.dump(card, f, indent=2)

    print(f"\nModel saved:      {config.MODEL_PATH}")
    print(f"Metrics saved:    {config.METRICS_PATH}")
    print(f"Model card saved: {config.MODEL_CARD_PATH}")
    print("Next: python evaluate.py   and   streamlit run app.py")


if __name__ == "__main__":
    main()
