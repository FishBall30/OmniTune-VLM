"""Recount existing mixture draws using audited LF costs; never resample data."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_pipeline.common import read_jsonl, sha256


def aggregate_mixture(rows, costs):
    counts = {name: Counter() for name in ("old_input_tokens", "lf_input_tokens", "supervised_tokens")}
    for row in rows:
        if row["id"] not in costs:
            raise ValueError("Mixture contains an unaudited ID")
        audit = costs[row["id"]]
        if audit["source"] != row["source"] or audit["previous_processor_input_tokens"] != row["token_count"]:
            raise ValueError("Mixture provenance differs from audited source/cost")
        if audit["truncated"] or not audit["visual_tokens_preserved"]:
            raise ValueError("Cannot use truncated records as a ready-to-train cost version")
        source = row["source"]
        counts["old_input_tokens"][source] += row["token_count"]
        counts["lf_input_tokens"][source] += audit["bounded"]["input_tokens"]
        counts["supervised_tokens"][source] += audit["bounded"]["supervised_tokens"]
    if not rows:
        raise ValueError("Empty mixture")
    return {"draws": len(rows), "unique_ids": len({row["id"] for row in rows}),
            **{name: {"total": sum(values.values()), "by_source": dict(values),
                      "ratios": {source: value / sum(values.values()) for source, value in values.items()}}
               for name, values in counts.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--mixture", nargs=2, action="append", metavar=("NAME", "PROVENANCE_JSONL"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() or a.output.is_symlink():
        p.error("Output must be new")
    audit = json.loads(a.audit.read_text(encoding="utf8"))
    if audit["per_source"] != 0:
        raise ValueError("Full-pool audit required")
    train = [row for row in audit["rows"] if row["split"] == "train_counted"]
    costs = {row["id"]: row for row in train}
    if len(costs) != len(train):
        raise ValueError("Duplicate audited training IDs")
    source_hashes = {value["sha256"] for value in audit["input_files"].values()}
    mixtures = {}
    for name, provenance in a.mixture:
        if name in mixtures:
            raise ValueError("Duplicate mixture name")
        path = Path(provenance)
        manifest_path = Path(str(path).removesuffix(".provenance.jsonl") + ".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if manifest["input_sha256"] not in source_hashes:
            raise ValueError("Mixture was created from a different frozen source")
        rows = read_jsonl(path)
        result = aggregate_mixture(rows, costs)
        if result["old_input_tokens"]["total"] != manifest["actual_budget"]:
            raise ValueError("Mixture provenance no longer matches recorded budget")
        result.update(provenance_sha256=sha256(path), manifest_sha256=sha256(manifest_path),
                      old_sampled_output_sha256=manifest["output_sha256"])
        mixtures[name] = result
    changed = [row for row in train if row["full"]["input_tokens"] != row["previous_processor_input_tokens"]]
    result = {"recorded_utc": datetime.now(timezone.utc).isoformat(),
              "cost_version": "lf-v0.9.3-qwen2vl-262144-fullpool-20261212-v1",
              "audit_sha256": sha256(a.audit), "script_sha256": sha256(__file__),
              "audited_train_records": len(train), "changed_input_cost_rows": len(changed),
              "changed_sources": dict(Counter(row["source"] for row in changed)),
              "input_delta_histogram": dict(Counter(row["full"]["input_tokens"] - row["previous_processor_input_tokens"]
                                                    for row in changed)),
              "mixtures": mixtures, "resampling_executed": False, "training_executed": False,
              "limitations": ["Recount of existing ordered replacement draws, not new A/B training or resampling.",
                              "Input cost differs from supervised cost; target definition must be fixed before new sampling.",
                              "Old artifacts remain frozen. Any resampling must use a new output/data version."]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
