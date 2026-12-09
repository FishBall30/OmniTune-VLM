"""Deterministic local Qwen2.5-VL inference; failed examples remain in output."""
import argparse
import time
from pathlib import Path

from PIL import Image

from data_pipeline.common import processor_messages, read_jsonl, sha256, write_json, write_jsonl


def main():
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--model", required=True, help="Merged model directory, not a LoRA adapter")
    p.add_argument("--revision")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-pixels", type=int, default=262144)
    a = p.parse_args()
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
                output = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            new = output[:, inputs["input_ids"].shape[1]:]
            text = processor.batch_decode(new, skip_special_tokens=True)[0]
            results.append({"id": row["id"], "prediction": text, "new_tokens": new.shape[1],
                            "latency_seconds": time.monotonic() - start})
        except (RuntimeError, ValueError, OSError) as exc:
            results.append({"id": row["id"], "prediction": "", "error": type(exc).__name__ + ": " + str(exc)})
        finally:
            for image in images:
                image.close()
        write_jsonl(a.output, results)
    write_json(a.output + ".manifest.json", {"model": a.model, "revision": a.revision,
               "input_sha256": sha256(a.input), "generation": {"do_sample": False, "max_new_tokens": a.max_new_tokens},
               "max_pixels": a.max_pixels, "count": len(results),
               "latency_scope": "serial end-to-end, includes preprocessing; NOT TTFT"})


if __name__ == "__main__":
    main()
