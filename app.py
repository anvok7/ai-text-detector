import html as _html
import json
import os
import re

import joblib
import streamlit as st

import config
import features  # noqa: F401  (needed so joblib can unpickle the model)

st.set_page_config(page_title="AI Text Detector", page_icon="🔍", layout="centered",
                   initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------
# Glass UI
# --------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif; }

.stApp {
  background:
    radial-gradient(900px 520px at 8% -8%, rgba(110,110,255,.55) 0%, transparent 60%),
    radial-gradient(800px 480px at 100% 8%, rgba(20,184,166,.38) 0%, transparent 58%),
    radial-gradient(700px 500px at 50% 112%, rgba(236,72,153,.25) 0%, transparent 60%),
    #0b0f1e;
  background-attachment: fixed;
}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"] { display: none !important; visibility: hidden; }
.block-container { max-width: 760px; padding-top: 3.2rem; padding-bottom: 3rem; }

.hero { text-align: center; margin-bottom: 2.2rem; }
.hero h1 { font-size: 2.3rem; font-weight: 700; letter-spacing: -.03em; margin: 0 0 .35rem 0;
  background: linear-gradient(135deg, #ffffff 20%, #b9c0ff 70%, #7ee7d8 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: rgba(238,240,255,.62); font-size: 1rem; font-weight: 400; margin: 0; }

.glass { background: rgba(255,255,255,.07); backdrop-filter: blur(20px) saturate(150%);
  -webkit-backdrop-filter: blur(20px) saturate(150%); border: 1px solid rgba(255,255,255,.15);
  border-radius: 24px; box-shadow: 0 10px 40px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.12);
  padding: 1.6rem 1.7rem; margin: 1.1rem 0; }
.label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase;
  color: rgba(238,240,255,.5); margin: 0 0 .5rem .2rem; font-weight: 600; }

/* text area */
div[data-baseweb="textarea"], div[data-baseweb="base-input"] {
  background: rgba(255,255,255,.07) !important; border: 1px solid rgba(255,255,255,.15) !important;
  border-radius: 20px !important; backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
  box-shadow: 0 10px 40px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.1); }
div[data-baseweb="textarea"]:focus-within { border-color: rgba(160,160,255,.7) !important;
  box-shadow: 0 0 0 3px rgba(139,139,255,.18), 0 10px 40px rgba(0,0,0,.3) !important; }
textarea { background: transparent !important; color: #f3f4ff !important; font-size: 1rem !important;
  line-height: 1.6 !important; padding: 1rem 1.1rem !important; }
textarea::placeholder { color: rgba(238,240,255,.35) !important; }

/* button */
[data-testid="stElementContainer"]:has([data-testid="stButton"]), [data-testid="stButton"],
[data-testid="stButton"] > button, div.stButton > button { width: 100% !important; }
div.stButton > button p { font-size: 1rem !important; font-weight: 600 !important; color: #fff !important; }
div.stButton > button { border: 1px solid rgba(255,255,255,.25); border-radius: 16px;
  padding: .75rem 1.4rem; font-weight: 600; font-size: 1rem; color: #fff;
  background: linear-gradient(135deg, rgba(124,124,255,.85), rgba(20,184,166,.8));
  box-shadow: 0 8px 28px rgba(100,100,255,.35), inset 0 1px 0 rgba(255,255,255,.3);
  transition: transform .15s ease, box-shadow .15s ease, filter .15s ease; }
div.stButton > button:hover { transform: translateY(-1px); filter: brightness(1.08);
  box-shadow: 0 12px 34px rgba(100,100,255,.45), inset 0 1px 0 rgba(255,255,255,.35);
  border-color: rgba(255,255,255,.4); color: #fff; }
div.stButton > button:active { transform: translateY(0); }

/* result */
.result { display: flex; gap: 2rem; align-items: center; flex-wrap: wrap; }
.ring { width: 150px; height: 150px; border-radius: 50%; display: grid; place-items: center; flex: none;
  box-shadow: 0 0 40px rgba(255,255,255,.05); }
.ring-inner { width: 116px; height: 116px; border-radius: 50%; background: rgb(17,21,42);
  display: flex; flex-direction: column; align-items: center; justify-content: center; }
.ring-num { font-size: 2rem; font-weight: 700; letter-spacing: -.03em; line-height: 1; }
.ring-lab { font-size: .68rem; color: rgba(238,240,255,.55); margin-top: .3rem;
  text-transform: uppercase; letter-spacing: .1em; }
.result-text { flex: 1; min-width: 240px; }
.chip { display: inline-block; padding: .38rem .95rem; border-radius: 999px; border: 1px solid;
  font-weight: 600; font-size: .95rem; margin-bottom: .6rem; }
.hint { color: rgba(238,240,255,.68); font-size: .92rem; margin: 0 0 1.1rem 0; line-height: 1.5; }
.meter { position: relative; display: flex; height: 8px; border-radius: 99px; overflow: visible;
  background: rgba(255,255,255,.08); }
.zone { height: 100%; opacity: .5; }
.zone.z1 { background: #34d399; border-radius: 99px 0 0 99px; }
.zone.z2 { background: #fbbf24; }
.zone.z3 { background: #fb7185; border-radius: 0 99px 99px 0; }
.dot { position: absolute; top: 50%; width: 16px; height: 16px; border-radius: 50%; background: #fff;
  transform: translate(-50%,-50%); box-shadow: 0 0 0 4px rgba(255,255,255,.2), 0 2px 10px rgba(0,0,0,.4); }
.meter-labels { display: flex; justify-content: space-between; font-size: .7rem;
  color: rgba(238,240,255,.45); margin-top: .55rem; }
.stats { display: flex; gap: .6rem; margin-top: 1rem; flex-wrap: wrap; }
.stats span { font-size: .75rem; color: rgba(238,240,255,.6); padding: .25rem .7rem; border-radius: 99px;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); }

/* notes + paragraph rows */
.note { text-align: center; font-size: .85rem; color: #fcd34d; padding: .55rem 1rem; margin: .8rem 0 0;
  border-radius: 14px; background: rgba(251,191,36,.1); border: 1px solid rgba(251,191,36,.25); }
.para { display: flex; align-items: center; gap: 1rem; padding: .65rem 0;
  border-top: 1px solid rgba(255,255,255,.08); }
.para:first-of-type { border-top: none; }
.para-text { flex: 1; font-size: .88rem; color: rgba(238,240,255,.75); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.para-bar { width: 110px; height: 6px; border-radius: 99px; background: rgba(255,255,255,.1); flex: none; overflow: hidden; }
.para-bar > div { height: 100%; border-radius: 99px; }
.para-pct { width: 44px; text-align: right; font-size: .85rem; font-weight: 600; flex: none; }

.footer { text-align: center; color: rgba(238,240,255,.4); font-size: .76rem; line-height: 1.6;
  margin-top: 1.6rem; padding: 0 1rem; }

/* expander */
[data-testid="stExpander"] { background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.12) !important;
  border-radius: 18px; backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); }
[data-testid="stExpander"] summary { color: rgba(238,240,255,.7); font-size: .9rem; }
[data-testid="stExpander"] p, [data-testid="stExpander"] li { color: rgba(238,240,255,.7); font-size: .88rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(s: str) -> str:
    """Collapse an HTML snippet to one line (Markdown would treat indented lines as code)."""
    return " ".join(line.strip() for line in s.strip().splitlines())


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(config.MODEL_PATH)


def load_card():
    if os.path.exists(config.MODEL_CARD_PATH):
        with open(config.MODEL_CARD_PATH) as f:
            return json.load(f)
    return {}


def verdict(p_ai: float):
    """-> (title, colour, hint)"""
    if p_ai >= config.AI_THRESHOLD_HIGH:
        return "Likely AI-generated", "#fb7185", "The writing style closely matches AI-generated text."
    if p_ai <= config.AI_THRESHOLD_LOW:
        return "Likely human-written", "#34d399", "The writing style looks like human writing."
    return "Uncertain", "#fbbf24", "The signals are mixed. Treat this result as inconclusive."


MAX_PARAGRAPHS = 12


def prob_color(p: float) -> str:
    return "#fb7185" if p >= config.AI_THRESHOLD_HIGH else "#34d399" if p <= config.AI_THRESHOLD_LOW else "#fbbf24"


def has_enough_latin_text(text: str) -> bool:
    """The model was trained on English only: refuse empty, numeric or non-Latin input."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) >= 0.7


def result_card(p_ai: float, n_words: int, n_chars: int) -> str:
    title, color, hint = verdict(p_ai)
    pct = round(p_ai * 100)
    low, high = config.AI_THRESHOLD_LOW * 100, config.AI_THRESHOLD_HIGH * 100
    return H(f"""
    <div class="glass result">
      <div class="ring" style="background: conic-gradient({color} {pct}%, rgba(255,255,255,.1) 0);">
        <div class="ring-inner"><span class="ring-num">{pct}%</span><span class="ring-lab">AI probability</span></div>
      </div>
      <div class="result-text">
        <div class="chip" style="color:{color}; border-color:{color}66; background:{color}1f;">{title}</div>
        <p class="hint">{hint}</p>
        <div class="meter">
          <div class="zone z1" style="width:{low}%"></div>
          <div class="zone z2" style="width:{high - low}%"></div>
          <div class="zone z3" style="width:{100 - high}%"></div>
          <div class="dot" style="left:{min(max(p_ai * 100, 1), 99)}%"></div>
        </div>
        <div class="meter-labels"><span>Human</span><span>Uncertain</span><span>AI</span></div>
        <div class="stats"><span>{n_words:,} words</span><span>{n_chars:,} characters</span></div>
      </div>
    </div>""")


def paragraph_card(paragraphs, probs) -> str:
    rows = ""
    for para, p in list(zip(paragraphs, probs))[:MAX_PARAGRAPHS]:
        c = prob_color(float(p))
        preview = _html.escape(para[:140]).replace("$", "&#36;")  # "$" would render as LaTeX
        rows += (f'<div class="para"><div class="para-text">{preview}</div>'
                 f'<div class="para-bar"><div style="width:{p * 100:.0f}%; background:{c};"></div></div>'
                 f'<div class="para-pct" style="color:{c}">{p * 100:.0f}%</div></div>')
    title = "Paragraph breakdown (AI probability)"
    if len(paragraphs) > MAX_PARAGRAPHS:
        title += f": first {MAX_PARAGRAPHS} of {len(paragraphs)}"
    return H(f'<div class="glass"><div class="label">{title}</div>{rows}</div>')


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
st.markdown(H("""
<div class="hero">
  <h1>AI Text Detector</h1>
  <p>Paste a text to estimate whether a person or an AI wrote it.</p>
</div>"""), unsafe_allow_html=True)

if not os.path.exists(config.MODEL_PATH):
    st.markdown('<div class="glass">No trained model found. Run <code>python run_pipeline.py</code> '
                '(or <code>python train_model.py</code>) first.</div>', unsafe_allow_html=True)
    st.stop()

model = load_model()
card = load_card()

text = st.text_area("Text to analyze", height=240, label_visibility="collapsed",
                    placeholder="Paste an article, essay, email or any other text here...")
analyze = st.button("Analyze text")

if analyze:
    if not has_enough_latin_text(text):
        st.markdown('<div class="note">Please paste some English text first.</div>', unsafe_allow_html=True)
    else:
        n_words, n_chars = len(text.split()), len(text)
        p_ai = float(model.predict_proba([text])[0, 1])

        st.markdown(result_card(p_ai, n_words, n_chars), unsafe_allow_html=True)
        if n_words < config.APP_MIN_WORDS_WARN:
            st.markdown(f'<div class="note">Only {n_words} words: results on very short text are unreliable.</div>',
                        unsafe_allow_html=True)

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.split()) >= 30]
        if len(paragraphs) >= 2:
            probs = model.predict_proba(paragraphs)[:, 1]
            st.markdown(paragraph_card(paragraphs, probs), unsafe_allow_html=True)

with st.expander("About this model"):
    st.write("TF-IDF word and character features plus stylometric features, classified with Logistic Regression.")
    if card:
        lines = []
        if card.get("trained_at"):
            lines.append(f"- Trained: {card['trained_at'].replace('T', ' ')}")
        if isinstance(card.get("training_rows"), int):
            lines.append(f"- Training texts: {card['training_rows']:,}")
        if card.get("heldout_accuracy") is not None:
            lines.append(f"- Held-out accuracy: {card['heldout_accuracy']:.1%}")
        if card.get("realworld_accuracy") is not None:
            lines.append(f"- Real-world test accuracy: {card['realworld_accuracy']:.1%}")
        if card.get("ai_generators"):
            lines.append("- AI models seen in training: " + ", ".join(card["ai_generators"]))
        st.markdown("\n".join(lines))

st.markdown(H("""
<div class="footer">Results are probabilities, not proof of authorship. The detector is less reliable on short,
edited or paraphrased text, on non-native English writing, and on AI models it was not trained on.</div>"""),
            unsafe_allow_html=True)