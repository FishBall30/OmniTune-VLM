"""Greedy evaluation by default; explicit seeded sampling for preference candidates."""
import argparse
import hashlib
import math
import time
from pathlib import Path

from PIL import Image

from data_pipeline.common import processor_messages, read_jsonl, sha256, write_json, write_jsonl


def generation_options(max_new_tokens=256, do_sample=False, num_candidates=1, temperature=0.7):
    if not 1 <= max_new_tokens <= 8192 or not 1 <= num_candidates <= 8:
        raise ValueError("max_new_tokens must be 1..8192 and num_candidates 1..8")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if num_candidates > 1 and not do_sample:
        raise ValueError("Multiple candidates require --do-sample; repeated greedy output is not sampling")
    options = {"max_new_tokens": max_new_tokens, "do_sample": do_sample,
               "num_return_sequences": num_candidates}
    if do_sample:
        options["temperature"] = temperature
        # Explicitly remove checkpoint-specific truncation defaults.
        options.update(top_k=0, top_p=1.0)
    return options


def record_seed(seed, record_id):
    if not 0 <= seed < 2**32:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    payload = f"{seed}\0{record_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def generate_for_record(model, inputs, options, seed, record_id, seed_function):
    """Seed actual framework RNGs immediately before generation, independent of row order."""
    effective_seed = record_seed(seed, record_id)
    seed_function(effective_seed)
    return model.generate(**inputs, **options), effective_seed


def generated_token_count(token_ids, eos_token_id):
    """Count through the first generated EOS, excluding batch padding after it."""
    eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
    return next((i + 1 for i, token in enumerate(token_ids) if token in eos_ids), len(token_ids))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", required=True, help="Merged model directory, not a LoRA adapter")
    p.add_argument("--revision")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-pixels", type=int, default=262144)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--num-candidates", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()
    options = generation_options(a.max_new_tokens, a.do_sample, a.num_candidates, a.temperature)
    record_seed(a.seed, "validate-seed")
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, set_seed
    if Path(a.model, "adapter_config.json").exists():
        raise ValueError("Merge adapter with its recorded base before evaluation")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(a.model, revision=a.revision,
                 torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(a.model, revision=a.revision, max_pixels=a.max_pixels)
    results = []
    for row in read_jsonl(a.input):
        images = []
        start = time.monotonic()
        try:
            for path in row.get("images", []):
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            prompt = processor.apply_chat_template(processor_messages(row), tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=images or None, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                output, effective_seed = generate_for_record(model, inputs, options, a.seed, row["id"], set_seed)
            new = output[:, inputs["input_ids"].shape[1]:]
            texts = processor.batch_decode(new, skip_special_tokens=True)
            if len(texts) != a.num_candidates:
                raise ValueError("Model returned an unexpected number of candidate sequences")
            for index, text in enumerate(texts):
                results.append({"id": row["id"] if a.num_candidates == 1 else f"{row['id']}::candidate:{index}",
                                "source_id": row["id"], "candidate_index": index, "seed": effective_seed,
                                "prediction": text,
                                "new_tokens": generated_token_count(new[index].tolist(), model.generation_config.eos_token_id),
                                "latency_seconds": time.monotonic() - start})
        except (RuntimeError, ValueError, OSError) as exc:
            for index in range(a.num_candidates):
                results.append({"id": row["id"] if a.num_candidates == 1 else f"{row['id']}::candidate:{index}",
                                "source_id": row["id"], "candidate_index": index,
                                "seed": record_seed(a.seed, row["id"]), "prediction": "",
                                "error": type(exc).__name__ + ": " + str(exc)})
        finally:
            for image in images:
                image.close()
        write_jsonl(a.output, results)
    write_json(a.output + ".manifest.json", {"model": a.model, "revision": a.revision,
               "input_sha256": sha256(a.input), "generation": options, "base_seed": a.seed,
               "seed_method": "SHA256(base_seed NUL source_id) first four bytes, little endian",
               "max_pixels": a.max_pixels, "count": len(results),
               "latency_scope": "serial end-to-end, includes preprocessing; NOT TTFT"})


if __name__ == "__main__":
    main()
