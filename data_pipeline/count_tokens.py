"""Count actual Qwen processor-expanded input tokens; no character heuristics."""
import argparse
from PIL import Image

from .common import processor_messages, read_jsonl, write_jsonl


def main():
    from transformers import AutoProcessor
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--max-pixels", type=int, default=262144)
    p.add_argument("--cutoff-len", type=int, default=2048)
    a = p.parse_args()
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision, max_pixels=a.max_pixels)
    rows = read_jsonl(a.input)
    accepted, rejected = [], []
    for row in rows:
        images = []
        for path in row.get("images", []):
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        try:
            messages = processor_messages(row, include_response=True)
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            encoded = processor(text=[rendered], images=images or None, return_tensors="pt")
            row["token_count"] = int(encoded["attention_mask"].sum())
            row["token_count_method"] = "Qwen AutoProcessor full untruncated sequence"
            row["token_count_model"] = a.model
            row["token_count_revision"] = a.revision
            row["max_pixels"] = a.max_pixels
            if row["token_count"] > a.cutoff_len:
                rejected.append({"id": row["id"], "reason": "exceeds_cutoff", "token_count": row["token_count"]})
            else:
                accepted.append(row)
        finally:
            for image in images:
                image.close()
    write_jsonl(a.output, accepted)
    write_jsonl(a.output + ".excluded.jsonl", rejected)


if __name__ == "__main__":
    main()
