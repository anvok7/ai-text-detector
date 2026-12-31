"""Run the whole project in order:  prepare data -> train -> evaluate.

    python run_pipeline.py                # everything
    python run_pipeline.py --skip-prepare # reuse data/processed/*.csv
"""
import argparse
import subprocess
import sys


def run(script, *extra):
    print(f"\n{'=' * 70}\n>>> python {script} {' '.join(extra)}\n{'=' * 70}")
    code = subprocess.call([sys.executable, script, *extra])
    if code != 0:
        sys.exit(f"{script} failed (exit code {code})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--skip-evaluate", action="store_true")
    a = ap.parse_args()

    if not a.skip_prepare:
        run("prepare_data.py")
    run("train_model.py")
    if not a.skip_evaluate:
        import os
        import config
        if os.path.exists(config.REALWORLD_CSV):
            run("evaluate.py")
    print("\nAll done. Launch the app with:  streamlit run app.py")
