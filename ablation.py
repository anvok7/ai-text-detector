import time

from sklearn.model_selection import GroupShuffleSplit

import config
from train_model import build_pipeline, load_training_data, score, source_weights

df = load_training_data()
split = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=config.SEED)
tr, te = next(split.split(df, groups=df["group"]))
train, test = df.iloc[tr], df.iloc[te]
hc3 = train[train["source"].str.startswith("hc3")]

variants = {
    "HC3 only, all features": (hc3, {}),
    "All data, word TF-IDF only": (train, {"features__char": "drop", "features__style": "drop"}),
    "All data, word + char": (train, {"features__style": "drop"}),
    "All data, full model": (train, {}),
}
for name, (data, changes) in variants.items():
    start = time.time()
    model = build_pipeline().set_params(**changes)
    model.fit(data["text"], data["label"], clf__sample_weight=source_weights(data))
    s = score(model, test)
    ah = score(model, test[test["source"] == "ahaitd"])
    print(f"{name:<28} acc={s['accuracy']:.3f} auc={s['roc_auc']:.3f} "
          f"AH&AITD acc={ah['accuracy']:.3f} time={time.time() - start:.0f}s", flush=True)
