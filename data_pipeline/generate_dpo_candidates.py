"""Generate on-policy original/degraded candidates without inventing preferences."""
import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageFilter

from .common import read_jsonl, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train")
    p.add_argument("output_dir")
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=250)
    a = p.parse_args()
    if not 1 <= a.limit <= 250:
        raise ValueError("Candidate budget: 1..250")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_jsonl(a.train) if r.get("images")][:a.limit]
    degraded = []
    for row in rows:
        paths = []
        for index, path in enumerate(row["images"]):
            target = out / f"blur_{len(degraded):04d}_{index}.png"
            with Image.open(path) as image:
                image.convert("RGB").filter(ImageFilter.GaussianBlur(4)).save(target)
            paths.append(str(target.resolve()))
        degraded.append(dict(row, images=paths))
    write_jsonl(out / "original.jsonl", rows)
    write_jsonl(out / "degraded.jsonl", degraded)
    for variant in ("original", "degraded"):
        subprocess.run([sys.executable, "-m", "eval.predict", str(out / f"{variant}.jsonl"),
                        str(out / f"{variant}_predictions.jsonl"), "--model", a.model], check=True)
    originals = {r["id"]: r for r in read_jsonl(out / "original_predictions.jsonl")}
    negatives = {r["id"]: r for r in read_jsonl(out / "degraded_predictions.jsonl")}
    candidates = []
    for row in rows:
        candidates.append(dict(row, chosen=row["response"], rejected=negatives[row["id"]]["prediction"],
                               original_model_answer=originals[row["id"]]["prediction"],
                               proposal_method="same_SFT_policy_original_vs_gaussian_blur_radius4",
                               generation_model=a.model, review_status="pending", reviewer="", evidence=""))
    write_jsonl(out / "candidates_to_review.jsonl", candidates)


if __name__ == "__main__":
    main()
