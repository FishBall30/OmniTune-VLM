"""Import a bounded local LLaVA instruction slice and already-authorized COCO assets."""
import argparse
import json
from pathlib import Path

from .common import sha256, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations")
    p.add_argument("image_root")
    p.add_argument("output")
    p.add_argument("--limit", type=int, default=400)
    a = p.parse_args()
    root = Path(a.image_root).resolve()
    result = []
    for index, row in enumerate(json.loads(Path(a.annotations).read_text(encoding="utf-8"))[:a.limit]):
        if not row.get("image"):
            continue
        image = (root / row["image"]).resolve()
        if not image.is_relative_to(root) or not image.is_file():
            raise ValueError("Missing or out-of-root image asset")
        messages = row["conversations"]
        if len(messages) < 2 or messages[0]["from"] != "human" or messages[1]["from"] != "gpt":
            raise ValueError("Expected first human/assistant instruction pair")
        digest = sha256(image)
        result.append({"id": "llava:" + str(row.get("id", index)), "source": "general",
                       "group_id": "image:" + digest, "asset_sha256": digest,
                       "images": [str(image)], "prompt": messages[0]["value"], "response": messages[1]["value"],
                       "annotation_sha256": sha256(a.annotations), "selection": "first_turn_only"})
    write_jsonl(a.output, result)


if __name__ == "__main__":
    main()
