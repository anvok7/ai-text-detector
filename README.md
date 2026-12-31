# AI-Generated Text Detector

TF-IDF (word + character) + stylometric features + Logistic Regression, trained on
**HC3**, **Defactify** and **AH&AITD**, with an honest evaluation and a Streamlit app.

## Quick start

```bash
pip install -r requirements.txt

# 1. Download the datasets yourself, then edit the 3 paths at the top of config.py
#    (HC3_PATH, DEFACTIFY_PATH, AHAITD_PATH). A path can be a file or a folder.
# 2. Run everything:
python run_pipeline.py          # prepare data -> train -> evaluate
streamlit run app.py            # launch the web app
```

Default dataset folders (just drop the downloaded files in, no config edit needed):

| Dataset | Folder | What to put there |
|---|---|---|
| HC3 | `data/external/hc3/` | raw HC3 file with `human_answers` / `chatgpt_answers` (e.g. `all.jsonl`, or the parquet you used before) |
| Defactify | `data/external/defactify/` | the train / validation / test parquet (or csv) files (`Text`, `Label_A`, `Label_B`) |
| AH&AITD | `data/external/ahaitd/` | the csv file(s) from Kaggle |

Missing datasets are skipped, so you can start with just one.

### Getting HC3 and Defactify (both are on Hugging Face)

**Option A, no code (browser):**
* HC3: open this link and it downloads the same parquet file your original `load_data.py` used, then move it into `data/external/hc3/`:
  `https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/refs%2Fconvert%2Fparquet/all/train/0000.parquet`
* Defactify: open `https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Text_Dataset`, go to the
  **Files and versions** tab, open the data folder and click the download icon on each train / validation / test
  file (`.parquet` or `.csv`). Put them in `data/external/defactify/`. Download just one copy of each split.

**Option B, one command:** `python download_datasets.py` downloads both into the right folders.

**AH&AITD** (Kaggle): download the file (.xlsx or .csv) into `data/external/ahaitd/`.

## Pipeline

| Step | Command | What it does |
|---|---|---|
| 1 | `python prepare_data.py` | Loads each dataset, cleans it into `data/processed/*.csv` (common schema: `text,label,source,generator,group`) |
| 2 | `python train_model.py` | Group-aware evaluation, per-source scores, real-world holdout, unseen-generator test, then trains and saves the final model |
| 3 | `python evaluate.py` | Scores your own never-trained-on texts per generator. `--text-file my.txt` scores one file |
| 4 | `streamlit run app.py` | Web interface with an "Uncertain" zone and paragraph breakdown |

`python run_pipeline.py --skip-prepare` reuses the processed CSVs.

## Results (held-out test, 15,897 texts, grouped by question/article)

| Test | Result |
|---|---|
| Overall accuracy / ROC-AUC | 95.3% / 0.992 |
| Hardest source (AH&AITD) accuracy | 73.5% |
| AI recall, ChatGPT-3.5 held out of training | 48.5% |
| AI recall, paraphrased text held out of training | 13.5% |

High in-distribution accuracy does not mean the detector generalizes equally well to unseen sources.

## Tests

`pip install -r requirements-dev.txt` then `python -m pytest`

## IMPORTANT: add your own Gemini / ChatGPT / Claude texts

None of the downloaded datasets contain Gemini or current ChatGPT/Claude output, which is exactly
what you want to detect. This is the single biggest improvement you can make.

```
data/realworld/human/*.txt          <- TEST ONLY: human texts (never trained on)
data/realworld/ai/gemini/*.txt      <- TEST ONLY: Gemini outputs
data/realworld/ai/chatgpt/*.txt     <- TEST ONLY: ChatGPT outputs

data/modern/human/*.txt             <- extra TRAINING human texts
data/modern/ai/<model-name>/*.txt   <- extra TRAINING AI texts
```

* Aim for 50+ texts per model for the test folder, 300+ for training. Use varied prompts
  (essays, emails, stories, opinions, summaries, casual style, "make it sound human").
* Human texts must be really human (ideally written before late 2022).
* Never put the same text in both `modern` and `realworld`.
* After `prepare_data.py`, `train_model.py` prints how well the model catches your test texts.
  That number is the best predictor of real-world behaviour.

## Reading the results

`results/metrics.json` and the console output show, per source: `accuracy`, `human_acc` (humans kept as
human), `ai_recall` (AI caught), `roc_auc`.

* **unseen generator** rows: the model was trained without that AI model, then tested on it.
* **realworld** rows: your own texts. If these are much lower than the held-out score, the model is
  over-fitted to the datasets' style: add more diverse data.
* Defactify human text is all news; if `source=defactify` looks great but the others are poor, the model
  may be learning "news style = human". Check the per-source lines.

## Settings you may want to change (`config.py`)

* `AHAITD_FLIP_LABELS` - the polarity check in step 1 tells you if the Kaggle labels look reversed.
* `AHAITD_TEXT_COL / LABEL_COL / SOURCE_COL` - only if auto-detection picks wrong columns.
* `AHAITD_EXCLUDE_GENERATORS = ["paraphrase"]` - drop paraphrase-model rows (they may be near-copies of human rows).
* `USE_CHAR_TFIDF = False`, `HC3_MAX_PER_CLASS`, `DEFACTIFY_MAX_*` - if you run out of memory/time.
* `RUN_LOGO = False` - skip the unseen-generator retraining to train faster.
* `LOGO_GENERATORS = ["GPT-4o", "Gemma-2-9B"]` - choose which generators to hold out.
* `AI_THRESHOLD_HIGH / LOW` - width of the "Uncertain" zone in the app.
* `FLATTEN_FORMATTING = False` - let the model use markdown/newlines as a cue (only sensible once your
  own `data/modern` texts include human text with the same formatting).

## Project layout

```
config.py            all settings and dataset paths
download_datasets.py optional: downloads HC3 + Defactify from Hugging Face
data_loaders.py      HC3 / Defactify / AH&AITD / .txt-folder loaders
prepare_data.py      step 1
features.py          text normalizer + stylometric features (shared by train/app)
train_model.py       step 2
evaluate.py          step 3
app.py               Streamlit app
run_pipeline.py      runs steps 1-3
data/external/       put the downloaded datasets here
data/processed/      generated CSVs
models/              trained model + model_card.json
results/             metrics.json, confusion_matrix.png, realworld_predictions.csv
```

## Limitations

* The output is a probability, not proof. Detectors make mistakes, are less reliable on short text,
  edited or paraphrased AI text, and can wrongly flag non-native English writers. Do not use it to
  accuse anyone.
* New AI models appear constantly: collect fresh samples and retrain periodically.
* English only.
* Check each dataset's license and cite the sources (HC3: Guo et al. 2023; Defactify: Roy et al.,
  arXiv:2510.22874; AH&AITD: Arslan, Kaggle).

## Troubleshooting

* `ModuleNotFoundError: features` when opening the app: run `streamlit run app.py` from the project folder.
* Model won't load after upgrading scikit-learn: retrain with `python train_model.py`.
* Defactify file skipped with "rows don't look ordered by article": use the original, unshuffled files.
* Memory error while training: set `USE_CHAR_TFIDF = False` or lower the dataset caps in `config.py`.
