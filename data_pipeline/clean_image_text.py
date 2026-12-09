"""Resolution/blur/pHash/optional CLIP cleaning with one audit row per input.

Never delete distinct questions on the same image: group related assets instead.
CLIP filtering is opt-in because 0.20 is a hypothesis, not a calibrated rule.
"""
import argparse
import math
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from .common import read_jsonl, sha256, validate_record, write_json, write_jsonl


class ClipScorer:
    def __init__(self, model_path, revision=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(model_path, revision=revision)
        self.model = CLIPModel.from_pretrained(model_path, revision=revision).eval()

    def __call__(self, image, text):
        with self.torch.inference_mode():
            inputs = self.processor(text=[text], images=image, return_tensors="pt", truncation=True)
            result = self.model(**inputs)
            return float((result.image_embeds * result.text_embeds).sum())


def clean(rows, min_side=64, blur_threshold=50.0, phash_distance=4, clip_scorer=None,
          clip_threshold=0.20):
    accepted, audit, known, seen = [], [], [], set()
    for original in rows:
        row = dict(original)
        record = {"id": row.get("id"), "accepted": False, "checks": {}}
        try:
            validate_record(row)
            if len(row.get("images", [])) != 1:
                raise ValueError("image cleaner expects exactly one image per row")
            path = Path(row["images"][0])
            with Image.open(path) as source:
                source.verify()
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            if min(image.size) < min_side:
                raise ValueError("below_min_resolution")
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            record["checks"]["laplacian_variance"] = blur
            if blur < blur_threshold:
                raise ValueError("below_blur_threshold")
            digest = sha256(path)
            phash = imagehash.phash(image)
            # Different QAs survive; near-identical assets share split identity.
            group = next((g for h, g in known if phash - h <= phash_distance), "asset:" + digest)
            known.append((phash, group))
            pair = (digest, row["prompt"].strip())
            if pair in seen:
                raise ValueError("duplicate_image_question")
            if clip_scorer is not None:
                score = float(clip_scorer(image, row["prompt"] + " " + row["response"]))
                record["checks"]["clip_cosine"] = score
                if not math.isfinite(score) or score < clip_threshold:
                    raise ValueError("below_clip_threshold")
            row.update(asset_sha256=digest, phash=str(phash), dedup_group=group)
            accepted.append(row)
            seen.add(pair)
            record.update(accepted=True, reason="accepted")
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            record["reason"] = str(exc)
        audit.append(record)
    return accepted, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--min-side", type=int, default=64)
    p.add_argument("--blur-threshold", type=float, default=50)
    p.add_argument("--phash-distance", type=int, default=4)
    p.add_argument("--clip-model")
    p.add_argument("--clip-revision")
    p.add_argument("--clip-threshold", type=float, default=.20)
    a = p.parse_args()
    scorer = ClipScorer(a.clip_model, a.clip_revision) if a.clip_model else None
    rows, audit = clean(read_jsonl(a.input), a.min_side, a.blur_threshold,
                        a.phash_distance, scorer, a.clip_threshold)
    write_jsonl(a.output, rows)
    write_jsonl(a.output + ".audit.jsonl", audit)
    write_json(a.output + ".manifest.json", {"input_sha256": sha256(a.input),
               "output_sha256": sha256(a.output), "options": vars(a),
               "clip_filter_executed": scorer is not None, "accepted": len(rows), "input_count": len(audit)})


if __name__ == "__main__":
    main()
