"""Export only training alignment examples and validation; keep test out of LF."""
import argparse
import shutil
from pathlib import Path

from data_pipeline.common import read_jsonl, sharegpt, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split_dir")
    p.add_argument("output_dir")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(Path(a.split_dir) / "train.jsonl")
    validation = read_jsonl(Path(a.split_dir) / "validation.jsonl")
    alignment = [sharegpt(r) for r in train if r["source"] == "domain" and r.get("images")]
    if not alignment:
        raise ValueError("No image-conditioned domain examples for Stage 1")
    write_json(out / "stage1.json", alignment)
    write_json(out / "validation.json", [sharegpt(r) for r in validation])
    shutil.copyfile("data/dataset_info.json", out / "dataset_info.json")


if __name__ == "__main__":
    main()
