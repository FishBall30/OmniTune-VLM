"""Small explicit interchange format; metadata never becomes a training target."""
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Expected object at {path}:{line_no}")
                rows.append(row)
    return rows


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_record(row):
    for key in ("id", "source", "group_id", "prompt", "response"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Record requires nonempty string {key}")
    if not isinstance(row.get("images", []), list):
        raise ValueError("images must be a list")


def sharegpt(row):
    validate_record(row)
    images = row.get("images", [])
    prompt = row["prompt"]
    if "<image>" not in prompt:
        prompt = "<image>" * len(images) + prompt
    if prompt.count("<image>") != len(images):
        raise ValueError(f"Image placeholder mismatch: {row['id']}")
    result = {"conversations": [{"from": "human", "value": prompt},
                                {"from": "gpt", "value": row["response"]}]}
    if images:
        result["images"] = [str(Path(p).resolve()) for p in images]
    return result


def processor_messages(row, include_response=False):
    """Preserve image/text interleaving exactly as exported training prompts.

    The corresponding PIL images must be passed to the processor in row.images
    order. Image entries here are placeholders, not external URLs.
    """
    training = sharegpt(row)
    parts = training["conversations"][0]["value"].split("<image>")
    content = []
    for index, part in enumerate(parts):
        if index:
            content.append({"type": "image"})
        if part:
            content.append({"type": "text", "text": part})
    messages = [{"role": "user", "content": content}]
    if include_response:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": row["response"]}]})
    return messages
