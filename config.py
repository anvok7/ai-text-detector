"""
Central configuration for the AI-text detector.

HOW TO USE
----------
1. Download the datasets yourself and put the files anywhere you like.
2. Edit the three paths in section 1 below (a path can be a single FILE or a
   FOLDER that contains the downloaded files).
3. Run:   python run_pipeline.py        (prepare data -> train -> evaluate)
   Then:  streamlit run app.py
"""

# =============================================================================
# 1. DATASET PATHS  <-- EDIT THESE
#    Set a path to None to skip that dataset.
# =============================================================================

# HC3 (Hello-SimpleAI/HC3). Raw file with human_answers / chatgpt_answers columns,
# e.g. all.jsonl, or the parquet file you used before. A processed CSV with
# columns text,label also works (but cannot be grouped by question).
HC3_PATH = "data/external/hc3"

# Defactify (Rajarshi-Roy-research/Defactify_Text_Dataset): the parquet/csv
# files of the train / validation / test splits (columns Text, Label_A, Label_B).
DEFACTIFY_PATH = "data/external/defactify"

# AH&AITD from Kaggle (arslandoula/ah-and-aitd-arslans-human-and-ai-text-database).
AHAITD_PATH = "data/external/ahaitd"

# AH&AITD column names. Leave as None to auto-detect; the script prints the
# columns it found. Fill these in only if auto-detection picks the wrong ones.
AHAITD_TEXT_COL = None
AHAITD_LABEL_COL = None
AHAITD_SOURCE_COL = None
AHAITD_FLIP_LABELS = False        # set True if the polarity check says labels are reversed
AHAITD_EXCLUDE_GENERATORS = []    # e.g. ["paraphrase"] to drop paraphrase-model rows

# =============================================================================
# 2. OPTIONAL: YOUR OWN TEXT FILES (strongly recommended, see README)
#    Layout inside each folder:   human/*.txt     ai/<generator-name>/*.txt
# =============================================================================
MODERN_TRAIN_DIR = "data/modern"        # extra TRAINING data (e.g. Gemini/ChatGPT/Claude outputs)
REALWORLD_TEST_DIR = "data/realworld"   # TEST ONLY data, never trained on (honest final check)

# =============================================================================
# 3. DATA PROCESSING
# =============================================================================
SEED = 42
MIN_WORDS = 20                  # drop texts shorter than this
MIN_CHARS, MAX_CHARS = 300, 2500  # long texts are cut to a random length in this range
HC3_MAX_PER_CLASS = 20000       # keep at most this many human / AI rows from HC3
DEFACTIFY_MAX_PER_AI_GENERATOR = 4000
DEFACTIFY_MAX_HUMAN = 8000
AHAITD_MAX_ROWS = None          # None = use all

# =============================================================================
# 4. MODEL
# =============================================================================
# Remove markdown and collapse newlines before any feature is computed. This
# stops the model from using formatting as a shortcut (Defactify's human text
# is flat while its AI text is full of markdown). Applied automatically at
# prediction time too.
FLATTEN_FORMATTING = True

USE_CHAR_TFIDF = True           # set False if you run out of memory
WORD_MAX_FEATURES = 200_000
CHAR_MAX_FEATURES = 200_000
LR_C = 1.0
N_JOBS = None

# =============================================================================
# 5. EVALUATION
# =============================================================================
TEST_SIZE = 0.2
RUN_LOGO = True                 # leave-one-generator-out test (retrains the model several times)
LOGO_GENERATORS = "auto"        # "auto", or a list like ["GPT-4o", "Gemma-2-9B"]

# =============================================================================
# 6. APP
# =============================================================================
AI_THRESHOLD_HIGH = 0.70        # >= this -> "Likely AI-generated"
AI_THRESHOLD_LOW = 0.30         # <= this -> "Likely human-written"; in between -> "Uncertain"
APP_MIN_WORDS_WARN = 40

# =============================================================================
# 7. OUTPUT LOCATIONS (normally no need to change)
# =============================================================================
PROCESSED_DIR = "data/processed"
HC3_CSV = f"{PROCESSED_DIR}/hc3.csv"
DEFACTIFY_CSV = f"{PROCESSED_DIR}/defactify.csv"
AHAITD_CSV = f"{PROCESSED_DIR}/ahaitd.csv"
MODERN_CSV = f"{PROCESSED_DIR}/modern.csv"
REALWORLD_CSV = f"{PROCESSED_DIR}/realworld_test.csv"
TRAIN_CSVS = [HC3_CSV, DEFACTIFY_CSV, AHAITD_CSV, MODERN_CSV]

MODEL_PATH = "models/ai_text_detector.joblib"
MODEL_CARD_PATH = "models/model_card.json"
RESULTS_DIR = "results"
METRICS_PATH = f"{RESULTS_DIR}/metrics.json"
CONFUSION_MATRIX_PATH = f"{RESULTS_DIR}/confusion_matrix.png"
