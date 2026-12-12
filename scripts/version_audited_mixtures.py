"""Create a new LF-cost metadata version and new A/B draws, keeping split IDs fixed."""
import argparse
import json
from pathlib import Path

import yaml

from data_pipeline.common import read_jsonl, sha256, sharegpt, write_json, write_jsonl
from data_pipeline.mix_dataset import mix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    if a.output_dir.exists() or a.output_dir.is_symlink() or a.report.exists() or a.report.is_symlink():
        p.error("Both output directory and public report must be new")
    audit = json.loads(a.audit.read_text(encoding="utf8"))
    if audit["per_source"] != 0 or sha256(a.train) not in {v["sha256"] for v in audit["input_files"].values()}:
        raise ValueError("A full audit of this exact frozen source is required")
    audited = [r for r in audit["rows"] if r["split"] == "train_counted"]
    rows = read_jsonl(a.train)
    if [r["id"] for r in rows] != [r["id"] for r in audited]:
        raise ValueError("Training IDs/order differ from full audit")
    version = "lf-v0.9.3-qwen2vl-262144-fullpool-20261212-v1"
    updated = []
    for row, measured in zip(rows, audited, strict=True):
        if row["token_count"] != measured["previous_processor_input_tokens"] or measured["truncated"]:
            raise ValueError("Old cost mismatch or truncated row")
        if not measured["visual_tokens_preserved"] or measured["source"] != row["source"]:
            raise ValueError("Visual token loss or source mismatch")
        new = dict(row)
        new.update(previous_processor_token_count=row["token_count"],
                   token_count=measured["bounded"]["input_tokens"],
                   token_count_method="Pinned LLaMA-Factory SFT preprocessor complete input",
                   supervised_token_count=measured["bounded"]["supervised_tokens"],
                   token_cost_version=version, token_cost_audit_sha256=sha256(a.audit))
        if any(new[key] != value for key, value in row.items() if key not in {"token_count", "token_count_method"}):
            raise AssertionError("Non-cost content changed")
        updated.append(new)
    a.output_dir.mkdir(parents=True)
    cost_path = a.output_dir / "train_lf_counted_v2.jsonl"
    write_jsonl(cost_path, updated)
    report = {"cost_version": version, "source_train_sha256": sha256(a.train), "audit_sha256": sha256(a.audit),
              "script_sha256": sha256(__file__), "cost_file_sha256": sha256(cost_path),
              "training_records": len(rows), "same_ids_order_and_non_cost_fields": True,
              "old_artifacts_overwritten": False, "test_read": False, "training_executed": False,
              "sampling_denominator": "LF full input tokens; not supervised tokens", "mixtures": {}}
    for name, config_path in (("pure", Path("configs/data_mix_pure.yaml")),
                              ("balanced", Path("configs/data_mix_balanced.yaml"))):
        config = yaml.safe_load(config_path.read_text(encoding="utf8"))
        draws, summary = mix(updated, config["ratios"], config["budget"], config["seed"], config["mode"])
        path = a.output_dir / f"{name}.json"
        write_json(path, [sharegpt(row) for row in draws])
        write_jsonl(str(path) + ".provenance.jsonl", draws)
        summary.update(input_sha256=sha256(cost_path), config_sha256=sha256(config_path),
                       output_sha256=sha256(path), provenance_sha256=sha256(str(path) + ".provenance.jsonl"),
                       cost_version=version, supervised_tokens=sum(row["supervised_token_count"] for row in draws))
        write_json(str(path) + ".manifest.json", summary)
        report["mixtures"][name] = summary
    a.report.parent.mkdir(parents=True, exist_ok=True)
    with a.report.open("x", encoding="utf8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
