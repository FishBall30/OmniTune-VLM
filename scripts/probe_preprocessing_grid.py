"""Compare direct Qwen image grids with pinned LF's image regularization path."""
import argparse
import json
import os
from pathlib import Path

from data_pipeline.common import read_jsonl, sha256
from scripts.audit_preprocessing import load_verified_upstream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "lf-source", "model-path", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--record-id", required=True)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        p.error("Output must be new")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    manifest_path = Path(__file__).resolve().parents[1] / "configs/lf_preprocessing_sources.json"
    manifest = json.loads(manifest_path.read_text())
    modules = load_verified_upstream(a.lf_source, manifest)
    from PIL import Image
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True, max_pixels=262144)
    processor.image_max_pixels, processor.image_min_pixels = 262144, 1024
    plugin = modules["template"].TEMPLATES["qwen2_vl"].mm_plugin
    row = next(row for row in read_jsonl(a.input) if row["id"] == a.record_id)
    if len(row.get("images", [])) != 1:
        raise ValueError("This focused probe expects one image")
    with Image.open(row["images"][0]) as image:
        original_size = image.size
        direct_grid = processor.image_processor([image.convert("RGB")], return_tensors="pt")["image_grid_thw"].tolist()
    lf_grid = plugin._get_mm_inputs(row["images"], [], [], processor)["image_grid_thw"].tolist()
    regularized = plugin._regularize_images(row["images"], image_max_pixels=262144, image_min_pixels=1024)["images"][0]
    result = {"record_id": row["id"], "input_sha256": sha256(a.input),
              "asset_sha256": sha256(row["images"][0]), "script_sha256": sha256(__file__),
              "upstream_manifest_sha256": sha256(manifest_path), "original_width_height": original_size,
              "lf_regularized_width_height": regularized.size, "direct_grid_thw": direct_grid,
              "lf_grid_thw": lf_grid, "direct_visual_tokens": direct_grid[0][1] * direct_grid[0][2] // 4,
              "lf_visual_tokens": lf_grid[0][1] * lf_grid[0][2] // 4,
              "scope": "One real image: pinned LF regularization before Qwen smart resize changes patch grid; no model."}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
