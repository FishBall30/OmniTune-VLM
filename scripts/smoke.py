"""CPU synthetic integration check; never reports model training or model accuracy."""
import argparse
import collections
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data_pipeline.clean_image_text import clean
from data_pipeline.common import sharegpt, write_json, write_jsonl
from data_pipeline.mix_dataset import grouped_split, mix
from data_pipeline.process_video import extract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="artifacts/synthetic_smoke")
    a = p.parse_args()
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for i in range(60):
        path = root / f"fixture_{i:03d}.png"
        Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)).save(path)
        rows.append({"id": f"synthetic:{i}", "group_id": f"synthetic:{i}", "source": ["domain", "general", "text"][i % 3],
                     "prompt": f"Fixture {i}", "response": "Synthetic fixture, not a visual label", "images": [str(path.resolve())],
                     "token_count": 100, "token_count_method": "synthetic_test_cost_not_model_tokens"})
    accepted, audit = clean(rows)
    splits = grouped_split(accepted, test_size=10, validation_size=8)
    write_jsonl(root / "clean_audit.jsonl", audit)
    for name, records in splits.items():
        write_jsonl(root / f"{name}.jsonl", records)
    report = {"evidence_tier": "synthetic_cpu_integration", "model_executed": False,
              "input_count": len(rows), "clean_count": len(accepted),
              "split_sizes": {k: len(v) for k, v in splits.items()},
              "source_counts": {k: dict(collections.Counter(r["source"] for r in v)) for k, v in splits.items()}}
    for name, ratios in [("pure", {"domain": 1.0}), ("balanced", {"domain": .6, "general": .2, "text": .2})]:
        values, summary = mix(splits["train"], ratios, budget=10000)
        write_json(root / f"{name}.json", [sharegpt(r) for r in values])
        report[name] = summary
    video = root / "scene_fixture.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    if not writer.isOpened():
        raise RuntimeError("MJPG codec unavailable")
    for i in range(30):
        writer.write(np.full((64, 64, 3), (0, 0, 255) if i >= 15 else (255, 0, 0), dtype=np.uint8))
    writer.release()
    frames = extract(video, root / "frames", max_frames=4, scan_fps=5)
    report["video"] = {"selected_frame_indices": [f["frame_index"] for f in frames], "max_frames": 4}
    write_json(root / "report.json", report)
    print(report)


if __name__ == "__main__":
    main()
