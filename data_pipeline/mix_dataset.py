"""Split before mixing, preserve connected asset groups, and measure token ratios."""
import argparse
import collections
import math
import random
from pathlib import Path

import yaml

from .common import read_jsonl, sha256, sharegpt, validate_record, write_json, write_jsonl


def grouped_split(rows, test_size=150, validation_size=100, seed=42):
    if test_size < 1 or validation_size < 1:
        raise ValueError("Keep nonempty validation and independent test partitions")
    parents = list(range(len(rows)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    aliases, ids, hashes, asset_hashes = {}, set(), [], {}
    for i, row in enumerate(rows):
        validate_record(row)
        if row["id"] in ids:
            raise ValueError(f"Duplicate record id: {row['id']}")
        ids.add(row["id"])
        keys = ["group:" + row["group_id"]]
        keys += [f"{key}:{row[key]}" for key in ("asset_sha256", "video_sha256", "dedup_group") if row.get(key)]
        for path in row.get("images", []):
            canonical = str(Path(path).resolve())
            if canonical not in asset_hashes:
                asset_hashes[canonical] = sha256(canonical)
            keys.append("asset_sha256:" + asset_hashes[canonical])
        for key in keys:
            if key in aliases:
                parents[find(i)] = find(aliases[key])
            aliases[key] = i
        # Also union bridges between near-duplicate clusters (transitive closure).
        if row.get("phash"):
            h = int(row["phash"], 16)
            for old, j in hashes:
                if (h ^ old).bit_count() <= 4:
                    parents[find(i)] = find(j)
            hashes.append((h, i))
    groups = collections.defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    grouped = list(groups.values())
    random.Random(seed).shuffle(grouped)
    result = {"test": [], "validation": [], "train": []}
    for group in grouped:
        destination = "test" if len(result["test"]) < test_size else "validation" if len(result["validation"]) < validation_size else "train"
        result[destination].extend(group)
    if not result["train"] or len(result["test"]) < test_size or len(result["validation"]) < validation_size:
        raise ValueError("Too few independent asset groups for requested holdouts")
    return result


def mix(rows, ratios, budget, seed=42, mode="tokens"):
    if mode not in {"tokens", "samples"} or budget < 1:
        raise ValueError("Invalid mode/budget")
    if not ratios or any(not math.isfinite(v) or v < 0 for v in ratios.values()) or not math.isclose(sum(ratios.values()), 1.0):
        raise ValueError("Source ratios must be finite, nonnegative and sum to one")
    pools = {source: [r for r in rows if r["source"] == source] for source, weight in ratios.items() if weight > 0}
    if any(not pool for pool in pools.values()):
        raise ValueError("A requested source has no training examples")
    rng = random.Random(seed)
    result, totals = [], collections.Counter()
    for source, pool in pools.items():
        rng.shuffle(pool)
        target = budget * ratios[source]
        index = 0
        # Whole examples may overshoot by one example; report actual ratio.
        while totals[source] < target:
            row = pool[index % len(pool)]
            cost = 1 if mode == "samples" else row.get("token_count")
            if isinstance(cost, bool) or not isinstance(cost, int) or cost <= 0:
                raise ValueError("Token mixing requires positive measured token_count for every row")
            result.append(dict(row))
            totals[source] += cost
            index += 1
    rng.shuffle(result)
    total = sum(totals.values())
    summary = {"mode": mode, "target_budget": budget, "actual_budget": total,
               "target_ratios": ratios, "actual_ratios": {k: v / total for k, v in totals.items()},
               "sample_count": len(result), "unique_ids": len({r["id"] for r in result}),
               "replacement_sampling": len(result) != len({r["id"] for r in result})}
    return result, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    s = sub.add_parser("split")
    s.add_argument("input")
    s.add_argument("output_dir")
    s.add_argument("--test-size", type=int, default=150)
    s.add_argument("--validation-size", type=int, default=100)
    s.add_argument("--seed", type=int, default=42)
    m = sub.add_parser("mix")
    m.add_argument("train")
    m.add_argument("config")
    m.add_argument("output")
    a = p.parse_args()
    if a.operation == "split":
        result = grouped_split(read_jsonl(a.input), a.test_size, a.validation_size, a.seed)
        for name, values in result.items():
            write_jsonl(Path(a.output_dir) / f"{name}.jsonl", values)
        write_json(Path(a.output_dir) / "split_manifest.json", {"input_sha256": sha256(a.input), "seed": a.seed,
                   "requested_test_size": a.test_size, "requested_validation_size": a.validation_size,
                   "counts": {k: len(v) for k, v in result.items()},
                   "source_counts": {k: dict(collections.Counter(r["source"] for r in v)) for k, v in result.items()},
                   "id_lists": {k: [r["id"] for r in v] for k, v in result.items()}})
    else:
        config = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        rows, summary = mix(read_jsonl(a.train), config["ratios"], config["budget"], config.get("seed", 42), config.get("mode", "tokens"))
        write_json(a.output, [sharegpt(r) for r in rows])
        write_jsonl(a.output + ".provenance.jsonl", rows)
        summary.update(input_sha256=sha256(a.train), config_sha256=sha256(a.config), output_sha256=sha256(a.output))
        write_json(a.output + ".manifest.json", summary)
        print(summary)


if __name__ == "__main__":
    main()
