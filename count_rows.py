"""Print the exact dataset sizes used in training/evaluation (matches train_model.py).

    python count_rows.py
"""
import os

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config
from train_model import load_training_data

print("=== Rows per processed CSV (before cross-dataset de-duplication) ===")
for p in config.TRAIN_CSVS + [config.REALWORLD_CSV]:
    if os.path.exists(p):
        d = pd.read_csv(p)
        print(f"{os.path.basename(p):<22} {len(d):>7}  human={int((d.label == 0).sum())}  AI={int((d.label == 1).sum())}")

print("\n=== Combined training data (what the model actually uses) ===")
df = load_training_data()
print(f"TOTAL rows: {len(df)}  (human={int((df.label == 0).sum())}, AI={int((df.label == 1).sum())})")
print(df.groupby(["source", "label"]).size().unstack(fill_value=0).to_string())
print("\nAI rows per generator:")
print(df[df.label == 1].groupby("generator").size().sort_values(ascending=False).to_string())

gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=config.SEED)
tr, te = next(gss.split(df, df["label"], groups=df["group"]))
test = df.iloc[te]
print(f"\n=== Group split (same seed as training) ===\ntrain={len(tr)}  test={len(te)}  "
      f"(test human={int((test.label == 0).sum())}, AI={int((test.label == 1).sum())})")
print("test rows per source:")
print(test.groupby("source").size().to_string())