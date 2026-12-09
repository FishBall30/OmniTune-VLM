"""Only export reviewed preference pairs with the same original conditioning image."""
import argparse

from .common import read_jsonl, sha256, sharegpt, write_json, write_jsonl


def build_pairs(candidates, forbidden_groups=()):
    pairs, audit, seen = [], [], set()
    for row in candidates:
        reason = None
        key = (row.get("group_id"), row.get("prompt"))
        if row.get("group_id") in forbidden_groups:
            reason = "held_out_group"
        elif row.get("review_status") != "approved" or not row.get("reviewer") or not row.get("evidence"):
            reason = "requires_human_review_and_visual_evidence"
        elif not row.get("chosen") or not row.get("rejected") or row["chosen"].strip() == row["rejected"].strip():
            reason = "empty_or_identical_answers"
        elif key in seen:
            reason = "duplicate_pair"
        if reason:
            audit.append({"id": row.get("id"), "accepted": False, "reason": reason})
            continue
        data = sharegpt(dict(row, response=row["chosen"]))
        data["conversations"] = data["conversations"][:-1]
        data["chosen"] = {"from": "gpt", "value": row["chosen"]}
        data["rejected"] = {"from": "gpt", "value": row["rejected"]}
        pairs.append(data)
        seen.add(key)
        audit.append({"id": row["id"], "accepted": True, "reviewer": row["reviewer"], "evidence": row["evidence"]})
    return pairs, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidates")
    p.add_argument("output")
    p.add_argument("--held-out", nargs="+", required=True, help="Both validation and test JSONL files")
    a = p.parse_args()
    held_out = [r for path in a.held_out for r in read_jsonl(path)]
    forbidden = {r["group_id"] for r in held_out}
    candidates = read_jsonl(a.candidates)
    # Asset aliases prevent changing group_id to bypass isolation.
    held_assets = {sha256(p) for r in held_out for p in r.get("images", [])}
    held_aliases = {(key, r[key]) for r in held_out for key in ("asset_sha256", "video_sha256", "dedup_group") if r.get(key)}
    for row in candidates:
        aliases = {(key, row[key]) for key in ("asset_sha256", "video_sha256", "dedup_group") if row.get(key)}
        if held_assets.intersection(sha256(p) for p in row.get("images", [])) or held_aliases.intersection(aliases):
            forbidden.add(row["group_id"])
    pairs, audit = build_pairs(candidates, forbidden)
    write_json(a.output, pairs)
    write_jsonl(a.output + ".audit.jsonl", audit)
    if not pairs:
        raise SystemExit("No reviewed non-leaking pairs; training must not proceed")


if __name__ == "__main__":
    main()
