"""Run from the project folder:  python -m pytest"""
from streamlit.testing.v1 import AppTest

from features import StyleFeatures, flatten_text

SAMPLE = ("I missed the bus again this morning, so I walked to college in the rain. "
          "It cost me $5 for tea and $3 for a snack, which was annoying. ") * 3


def analyze(text):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.text_area[0].input(text)
    app.button[0].click().run()
    assert not app.exception
    return " ".join(m.value for m in app.markdown)


def test_flatten_removes_formatting():
    assert flatten_text("## Title\n- **bold** item") == "Title bold item"


def test_style_feature_count():
    assert StyleFeatures().transform([SAMPLE, ""]).shape == (2, 20)


def test_app_scores_english_text():
    assert "AI probability" in analyze(SAMPLE)


def test_app_rejects_empty_numeric_and_non_latin():
    for bad in ["", "12345 !!!", "यह हिंदी में लिखा गया है"]:
        assert "Please paste some English text" in analyze(bad)


def test_app_long_input_is_labelled():
    out = analyze("\n\n".join([SAMPLE] * 14))
    assert "first 12 of 14" in out and "&#36;5" in out
