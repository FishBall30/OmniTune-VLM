"""Combine explicit input manifests without overwriting duplicate identities."""
import argparse

from .common import read_jsonl, validate_record, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("inputs", nargs="+")
    a = p.parse_args()
    rows, seen = [], set()
    for path in a.inputs:
        for row in read_jsonl(path):
            validate_record(row)
            if row["id"] in seen:
                raise ValueError(f"Duplicate record id: {row['id']}")
            seen.add(row["id"])
            rows.append(row)
    write_jsonl(a.output, rows)


if __name__ == "__main__":
    main()
