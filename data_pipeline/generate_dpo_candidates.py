"""Generate on-policy original/degraded candidates without inventing preferences."""
import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageFilter

from .common import read_jsonl, sha256, write_json, write_jsonl
from eval.predict import generation_options, record_seed


def prediction_command(source, output, model, num_candidates, seed, temperature):
    generation_options(do_sample=True, num_candidates=num_candidates, temperature=temperature)
    record_seed(seed, "validate-seed")
    return [sys.executable, "-m", "eval.predict", str(source), str(output), "--model", model,
            "--do-sample", "--num-candidates", str(num_candidates), "--seed", str(seed),
            "--temperature", str(temperature)]


def assemble_candidates(rows, originals, negatives, model, num_candidates, seed, temperature):
    def index_predictions(values):
        mapping = {(r["source_id"], r["candidate_index"]): r for r in values}
        expected = {(r["id"], i) for r in rows for i in range(num_candidates)}
        if len(mapping) != len(values) or set(mapping) != expected:
            raise ValueError("Candidate predictions must cover exactly all source IDs and candidate indices")
        return mapping

    positive_map, negative_map = index_predictions(originals), index_predictions(negatives)
    candidates = []
    for row in rows:
        for index in range(num_candidates):
            original, degraded = positive_map[row["id"], index], negative_map[row["id"], index]
            expected_seed = record_seed(seed, row["id"])
            if original.get("seed") != expected_seed or degraded.get("seed") != expected_seed:
                raise ValueError("Prediction seed provenance does not match this generation run")
            candidates.append(dict(row, id=f"{row['id']}::candidate:{index}", source_id=row["id"],
                candidate_index=index,
                chosen="" if original.get("error") else original["prediction"],
                rejected="" if degraded.get("error") else degraded["prediction"],
                reference_annotation=row["response"], original_model_answer=original["prediction"],
                chosen_source="unreviewed_original_image_policy_sample",
                proposal_method="sampled_SFT_original_vs_gaussian_blur_radius4",
                generation_model=model, generation_seed=expected_seed, generation_base_seed=seed,
                generation_temperature=temperature, generation_num_candidates=num_candidates,
                generation_errors={k: value["error"] for k, value in (("original", original), ("degraded", degraded)) if value.get("error")},
                review_status="pending", reviewer="", evidence=""))
    return candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train")
    p.add_argument("output_dir")
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=250)
    p.add_argument("--num-candidates", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()
    generation_options(do_sample=True, num_candidates=a.num_candidates, temperature=a.temperature)
    record_seed(a.seed, "validate-seed")
    if not 1 <= a.limit <= 250 or a.limit * a.num_candidates > 250:
        raise ValueError("Candidate budget: limit * num_candidates must be 1..250")
    out = Path(a.output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty; use a new run directory")
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_jsonl(a.train) if r.get("images")][:a.limit]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Nonempty image training rows with unique IDs required")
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
        subprocess.run(prediction_command(out / f"{variant}.jsonl", out / f"{variant}_predictions.jsonl",
                       a.model, a.num_candidates, a.seed, a.temperature), check=True)
    candidates = assemble_candidates(rows, read_jsonl(out / "original_predictions.jsonl"),
                    read_jsonl(out / "degraded_predictions.jsonl"), a.model, a.num_candidates, a.seed, a.temperature)
    write_jsonl(out / "candidates_to_review.jsonl", candidates)
    write_json(out / "candidate_manifest.json", {"train_sha256": sha256(a.train), "model": a.model,
               "source_count": len(rows), "candidate_count": len(candidates),
               "num_candidates": a.num_candidates, "seed": a.seed, "temperature": a.temperature,
               "review_status": "pending", "heldout_policy": "Input must be train partition; build_dpo_pairs requires independent held-out files",
               "prediction_manifests": {variant: sha256(out / f"{variant}_predictions.jsonl.manifest.json")
                                        for variant in ("original", "degraded")}})


if __name__ == "__main__":
    main()
