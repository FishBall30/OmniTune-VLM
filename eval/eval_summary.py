"""Join complete predictions to gold; report slices and Wilson intervals.

This local protocol is not an official VLMEvalKit benchmark score.
"""
import argparse
import collections
import math
import re
from decimal import Decimal, InvalidOperation

from data_pipeline.common import read_jsonl, sha256, write_json


def normalize(value):
    return " ".join(str(value).strip().lower().split())


def numeric(value):
    text = normalize(value).replace(",", "")
    scale = .01 if text.endswith("%") else 1
    try:
        result = float(text.rstrip("%")) * scale
        return result if math.isfinite(result) else None
    except ValueError:
        return None


def gsm8k_final(value):
    """Strict explicit final answer extraction; never guess the last rationale number."""
    text = str(value).strip().replace(",", "")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    patterns = [rf"####\s*({number})\s*$", rf"\\boxed\{{\s*({number})\s*\}}\s*\.?$",
                rf"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*\$?({number})\s*\.?$",
                rf"^\$?({number})\s*$"]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                return Decimal(match.group(1))
            except InvalidOperation:
                return None
    return None


def score(prediction, answer, metric):
    if metric == "exact_match":
        return normalize(prediction) == normalize(answer)
    if metric == "chart_relaxed":
        pred, gold = numeric(prediction), numeric(answer)
        if pred is not None and gold is not None:
            return abs(pred - gold) <= .05 * abs(gold) if gold else pred == 0
        return normalize(prediction) == normalize(answer)
    if metric == "gsm8k_final":
        pred, gold = gsm8k_final(prediction), gsm8k_final(answer)
        return pred is not None and gold is not None and pred == gold
    raise ValueError(f"Unsupported metric: {metric}")


def wilson(successes, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0, center - half), min(1, center + half)]


def evaluate(gold, predictions):
    if not gold:
        raise ValueError("Empty evaluation set")
    gold_map = {r["id"]: r for r in gold}
    pred_map = {r["id"]: r for r in predictions}
    if len(gold_map) != len(gold) or len(pred_map) != len(predictions):
        raise ValueError("Duplicate evaluation ids")
    if gold_map.keys() != pred_map.keys():
        raise ValueError("Predictions must cover exactly the gold IDs, no silent dropped failures")
    slices, details = collections.defaultdict(list), []
    for key, row in gold_map.items():
        pred = pred_map[key]
        if not isinstance(pred.get("prediction"), str):
            raise ValueError("prediction must be a string; use explicit error field for failed inference")
        metric = row.get("metric", "exact_match")
        correct = not pred.get("error") and score(pred["prediction"], row["response"], metric)
        slices[row["source"]].append(int(correct))
        slices["all"].append(int(correct))
        details.append({"id": key, "correct": bool(correct), "metric": metric, "error": pred.get("error")})
    return {"protocol": "local_explicit_v1", "slices": {name: {"n": len(values), "correct": sum(values),
             "accuracy": sum(values) / len(values), "wilson_95": wilson(sum(values), len(values))}
             for name, values in slices.items()}, "details": details,
             "limitation": "Intervals assume independent records; grouped questions require cluster bootstrap for population inference."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gold")
    p.add_argument("predictions")
    p.add_argument("output")
    a = p.parse_args()
    result = evaluate(read_jsonl(a.gold), read_jsonl(a.predictions))
    result.update(gold_sha256=sha256(a.gold), predictions_sha256=sha256(a.predictions))
    write_json(a.output, result)
    print(result["slices"])


if __name__ == "__main__":
    main()
