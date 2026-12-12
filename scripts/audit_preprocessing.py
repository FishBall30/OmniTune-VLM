"""Run pinned upstream LF SFT preprocessing without loading model weights.

This imports verified, unmodified upstream modules under an isolated namespace,
avoiding package __init__ side effects that import the training stack. It is not
a Trainer, collator, optimizer, forward/backward or GPU integration audit.
"""
import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
import types
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from data_pipeline.common import read_jsonl, sha256, sharegpt


def load_verified_upstream(source, manifest):
    base = (Path(source) / "src" / "llamafactory").resolve()
    for name, expected in manifest["files_sha256"].items():
        if sha256(base / name) != expected:
            raise ValueError(f"Upstream source hash mismatch: {name}")
    prefix = "omnitune_lf_audit"
    if any(name == prefix or name.startswith(prefix + ".") for name in sys.modules):
        raise RuntimeError("Run one upstream audit per process")
    for suffix in ("", ".extras", ".data", ".data.processor"):
        package = types.ModuleType(prefix + suffix)
        package.__path__ = [str(base.joinpath(*suffix.strip(".").split("."))) if suffix else str(base)]
        sys.modules[package.__name__] = package
    modules = {name: importlib.import_module(prefix + ".data." + name)
               for name in ("template", "parser", "converter", "processor.supervised")}
    loaded = {str(Path(module.__file__).relative_to(base)).replace("\\", "/")
              for name, module in sys.modules.items()
              if name.startswith(prefix + ".") and getattr(module, "__file__", None)}
    if not loaded <= manifest["files_sha256"].keys():
        raise ValueError(f"Unverified upstream modules imported: {loaded - manifest['files_sha256'].keys()}")
    return modules


def summarize_labels(input_ids, labels, image_token_id):
    if len(input_ids) != len(labels) or not input_ids:
        raise ValueError("Input/label length mismatch or empty sequence")
    supervised = [i for i, label in enumerate(labels) if label != -100]
    if not supervised or supervised[0] == 0:
        raise ValueError("Expected masked prompt followed by a nonempty assistant target")
    if supervised != list(range(supervised[0], len(labels))):
        raise ValueError("Expected one contiguous assistant target for this single-turn audit")
    if any(labels[i] != input_ids[i] for i in supervised):
        raise ValueError("Supervised labels differ from corresponding input IDs")
    if any(labels[i] != -100 for i, token in enumerate(input_ids) if token == image_token_id):
        raise ValueError("Image tokens must not be supervised")
    return {"input_tokens": len(input_ids), "supervised_tokens": len(supervised),
            "masked_tokens": supervised[0], "image_tokens": input_ids.count(image_token_id),
            "labels_sha256": hashlib.sha256(json.dumps(labels).encode()).hexdigest(),
            "input_ids_sha256": hashlib.sha256(json.dumps(input_ids).encode()).hexdigest()}


def select_rows(rows, per_source):
    if per_source == 0:
        return rows
    selected = []
    for source in sorted({row["source"] for row in rows}):
        group = [row for row in rows if row["source"] == source]
        # Largest already-recorded cost first; no query/label quality selection.
        group.sort(key=lambda row: (-row.get("token_count", 0), row["id"]))
        selected.extend(group[:per_source])
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lf-source", type=Path, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-source", type=int, default=3, help="0 audits all rows; test split must stay locked")
    p.add_argument("--cutoff-len", type=int, default=2048)
    p.add_argument("--max-pixels", type=int, default=262144)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        p.error("Output must be new; previous evidence cannot be overwritten")
    if a.per_source < 0 or a.cutoff_len < 2 or a.cutoff_len > 131072 or a.max_pixels < 1024:
        p.error("Invalid sample, cutoff or pixel budget")
    if any("test" in path.stem.lower() for path in a.input):
        p.error("Keep the held-out test split locked")
    manifest_path = Path(__file__).resolve().parents[1] / "configs/lf_preprocessing_sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    modules = load_verified_upstream(a.lf_source, manifest)
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(a.model_path, local_files_only=True, max_pixels=a.max_pixels)
    # Same image attributes assigned by upstream model.patcher.patch_processor;
    # no model object is instantiated by this scoped audit.
    processor.image_max_pixels = a.max_pixels
    processor.image_min_pixels = 1024
    tokenizer = processor.tokenizer
    args = types.SimpleNamespace(template="qwen2_vl", train_on_prompt=False, mask_history=False,
                                 tool_format=None, default_system=None, enable_thinking=True,
                                 cutoff_len=a.cutoff_len, media_dir="")
    template = modules["template"].get_template_and_fix_tokenizer(tokenizer, args)
    dataset_attr = modules["parser"].DatasetAttr("file", "audit", formatting="sharegpt", images="images")
    converter = modules["converter"].SharegptDatasetConverter(dataset_attr, args)
    encoder = modules["processor.supervised"].SupervisedDatasetProcessor(template, tokenizer, processor, args)
    image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    results, inputs = [], {}
    for path in a.input:
        rows = read_jsonl(path)
        selected = select_rows(rows, a.per_source)
        inputs[str(path)] = {"sha256": sha256(path), "available": len(rows), "selected": len(selected)}
        for row in selected:
            exported = sharegpt(row)
            exported.setdefault("images", None)  # same nullable column supplied by HF JSON dataset loading
            aligned = converter(exported)
            batch = {key: [value] for key, value in aligned.items()}
            args.cutoff_len = 131072
            full = encoder.preprocess_dataset(batch)
            args.cutoff_len = a.cutoff_len
            bounded = encoder.preprocess_dataset(batch)
            if len(full["input_ids"]) != 1 or len(bounded["input_ids"]) != 1:
                raise ValueError("Upstream processor dropped an audited row")
            before = summarize_labels(full["input_ids"][0], full["labels"][0], image_token_id)
            after = summarize_labels(bounded["input_ids"][0], bounded["labels"][0], image_token_id)
            target = tokenizer.encode(row["response"] + "<|im_end|>\n", add_special_tokens=False)
            full_target = [label for label in full["labels"][0] if label != -100]
            if full_target != target:
                raise ValueError("Untruncated supervised target differs from response plus Qwen terminator")
            result = {"split": path.stem, "id": row["id"], "source": row["source"],
                      "images": len(row.get("images", [])), "full": before, "bounded": after,
                      "assistant_only_verified": True,
                      "truncated": full["input_ids"][0] != bounded["input_ids"][0],
                      "visual_tokens_preserved": before["image_tokens"] == after["image_tokens"],
                      "previous_processor_input_tokens": row.get("token_count")}
            results.append(result)
            print(json.dumps({key: result[key] for key in ("split", "id", "source", "truncated")}), flush=True)
    totals = {}
    for split, source in sorted({(row["split"], row["source"]) for row in results}):
        subset = [row for row in results if row["split"] == split and row["source"] == source]
        totals[f"{split}/{source}"] = {"records": len(subset), **dict(Counter({
            key: sum(row["bounded"][key] for row in subset)
            for key in ("input_tokens", "supervised_tokens", "masked_tokens", "image_tokens")}))}
    report = {"recorded_utc": datetime.now(timezone.utc).isoformat(), "upstream": manifest,
              "model_revision": a.model_revision, "processor_files_sha256": {
                  path.name: sha256(path) for path in a.model_path.iterdir() if path.is_file()},
              "input_files": inputs, "per_source": a.per_source, "cutoff_len": a.cutoff_len,
              "image_max_pixels": a.max_pixels, "rows": results, "totals": totals,
              "truncated_rows": sum(row["truncated"] for row in results),
              "visual_token_loss_rows": sum(not row["visual_tokens_preserved"] for row in results),
              "training_executed": False, "source_git_head": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], text=True).strip(),
              "audit_script_sha256": sha256(__file__),
              "environment": {name: version(name) for name in
                              ("torch", "transformers", "datasets", "numpy", "peft", "accelerate")},
              "scope": "Verified unmodified upstream converter, template, multimodal plugin and SFT processor; namespace package loading skips training package initializers.",
              "limitations": ["No model weights, collator/position IDs, loss, gradients, training or inference.",
                              "Single-turn exported image/text records; no native-video decoding or DPO.",
                              "Largest prior-token-cost records then stable IDs if sampled; not random or representative quality benchmark.",
                              "Pixel attributes set explicitly as in upstream patch_processor; full loader integration remains pending."]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"rows": len(results), "truncated": report["truncated_rows"], "totals": totals}))
    if report["visual_token_loss_rows"]:
        raise SystemExit("Visual token loss detected; do not train these rows")


if __name__ == "__main__":
    main()
