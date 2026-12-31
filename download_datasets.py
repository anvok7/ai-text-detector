"""OPTIONAL helper: download HC3 and Defactify from Hugging Face into data/external/.

    python download_datasets.py

(AH&AITD is on Kaggle: download it by hand into data/external/ahaitd/.)
Needs internet access and `pip install huggingface_hub`.
You can instead download the same files by hand in the browser (see README).
"""
import urllib.request
from pathlib import Path

HC3_URL = ("https://huggingface.co/datasets/Hello-SimpleAI/HC3/"
           "resolve/refs%2Fconvert%2Fparquet/all/train/0000.parquet")   # same file your original load_data.py used
HC3_DIR = Path("data/external/hc3")
DEFACTIFY_DIR = Path("data/external/defactify")


def download_hc3():
    HC3_DIR.mkdir(parents=True, exist_ok=True)
    target = HC3_DIR / "hc3_all_train.parquet"
    if target.exists():
        print(f"HC3 already downloaded: {target}")
        return
    print("Downloading HC3 ...")
    urllib.request.urlretrieve(HC3_URL, target)
    print(f"  saved {target} ({target.stat().st_size / 1e6:.1f} MB)")


def download_defactify():
    from huggingface_hub import snapshot_download
    DEFACTIFY_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading Defactify ...")
    snapshot_download(
        repo_id="Rajarshi-Roy-research/Defactify_Text_Dataset",
        repo_type="dataset",
        local_dir=str(DEFACTIFY_DIR),
        allow_patterns=["*.parquet", "*.csv", "*.json", "*.jsonl"],
    )
    files = [p for p in DEFACTIFY_DIR.rglob("*") if p.suffix in {".parquet", ".csv", ".json", ".jsonl"}]
    print(f"  {len(files)} data file(s) in {DEFACTIFY_DIR}:")
    for p in files:
        print("   -", p.relative_to(DEFACTIFY_DIR))


if __name__ == "__main__":
    download_hc3()
    download_defactify()
    print("\nDone. Download AH&AITD from Kaggle into data/external/ahaitd/, then run: python run_pipeline.py")
