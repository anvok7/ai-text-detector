"""Step 3: check the saved model on texts it has never seen.

    python evaluate.py                       # evaluate data/realworld (built by prepare_data.py)
    python evaluate.py --text-file my.txt    # score a single text file
    python evaluate.py --csv other.csv       # any CSV with text,label[,generator]
"""
import argparse
import os
import sys

import joblib
import pandas as pd

import config
import features  # noqa: F401  (needed so joblib can unpickle the model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file")
    ap.add_argument("--csv", default=config.REALWORLD_CSV)
    args = ap.parse_args()

    if not os.path.exists(config.MODEL_PATH):
        sys.exit("Model not found. Run `python train_model.py` first.")
    model = joblib.load(config.MODEL_PATH)

    if args.text_file:
        text = open(args.text_file, encoding="utf-8", errors="ignore").read()
        p = float(model.predict_proba([text])[0, 1])
        verdict = ("Likely AI-generated" if p >= config.AI_THRESHOLD_HIGH
                   else "Likely human-written" if p <= config.AI_THRESHOLD_LOW else "Uncertain")
        print(f"P(AI) = {p:.1%}  ->  {verdict}")
        return

    if not os.path.exists(args.csv):
        sys.exit(f"{args.csv} not found. Put texts in {config.REALWORLD_TEST_DIR}/human and "
                 f"{config.REALWORLD_TEST_DIR}/ai/<generator>/ and run `python prepare_data.py`.")

    df = pd.read_csv(args.csv)
    df["p_ai"] = model.predict_proba(df["text"])[:, 1]
    df["pred_ai"] = (df["p_ai"] >= 0.5).astype(int)
    df["correct"] = (df["pred_ai"] == df["label"]).astype(int)
    if "generator" not in df:
        df["generator"] = df["label"].map({0: "human", 1: "ai"})

    print(f"\n{len(df)} texts from {args.csv}\n")
    table = (df.groupby(["label", "generator"])
               .agg(n=("text", "size"), accuracy=("correct", "mean"), mean_p_ai=("p_ai", "mean"))
               .round(3))
    print(table.to_string())
    print(f"\nOverall accuracy @0.5: {df['correct'].mean():.3f}")
    print(f"Human texts correctly kept as human: {df.loc[df.label == 0, 'correct'].mean():.3f}")
    print(f"AI texts correctly caught:           {df.loc[df.label == 1, 'correct'].mean():.3f}")

    out = os.path.join(config.RESULTS_DIR, "realworld_predictions.csv")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df.drop(columns=["text"]).assign(preview=df["text"].str[:100]).to_csv(out, index=False)
    print(f"\nPer-text predictions saved to {out}")


if __name__ == "__main__":
    main()
