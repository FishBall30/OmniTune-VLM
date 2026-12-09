"""Download bounded public ChartQA/GSM8K train slices with resolved revisions.

Original assets remain ignored by Git; source licenses do not become Apache-2.0.
"""
import argparse
import hashlib
from pathlib import Path

from .common import sha256, write_json, write_jsonl


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["chartqa", "gsm8k"])
    p.add_argument("output_dir")
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--revision", default="main")
    a = p.parse_args()
    if not 1 <= a.limit <= 2000:
        raise ValueError("Download budget must be 1..2000 rows")
    dataset = "HuggingFaceM4/ChartQA" if a.kind == "chartqa" else "openai/gsm8k"
    revision = HfApi().dataset_info(dataset, revision=a.revision).sha
    data = load_dataset(dataset, name="main" if a.kind == "gsm8k" else None,
                        split="train", revision=revision, streaming=True)
    out = Path(a.output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, item in enumerate(data.take(a.limit)):
        if a.kind == "chartqa":
            path = out / "images" / f"{index:05d}.png"
            item["image"].convert("RGB").save(path)
            digest = sha256(path)
            row = {"id": f"chartqa:{revision[:8]}:{index}", "source": "domain", "group_id": "image:" + digest,
                   "images": [str(path.resolve())], "asset_sha256": digest, "prompt": item["query"],
                   "response": str(item["label"][0]), "metric": "chart_relaxed"}
        else:
            question = item["question"]
            row = {"id": f"gsm8k:{revision[:8]}:{index}", "source": "text",
                   "group_id": "text:" + hashlib.sha256(question.encode()).hexdigest(),
                   "prompt": question, "response": item["answer"], "images": [], "metric": "gsm8k_final"}
        row.update(dataset=dataset, revision=revision, original_split="train")
        rows.append(row)
    write_jsonl(out / "records.jsonl", rows)
    write_json(out / "source_manifest.json", {"dataset": dataset, "revision": revision, "split": "train",
               "selection": "first_n_streaming", "n": len(rows), "requested_n": a.limit,
               "dataset_card": f"https://huggingface.co/datasets/{dataset}",
               "license_card_value": "gpl-3.0" if a.kind == "chartqa" else "mit"})


if __name__ == "__main__":
    main()
