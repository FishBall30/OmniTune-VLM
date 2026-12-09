"""Validate artifacts and launch pinned LLaMA-Factory; dry-run never claims training."""
import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

from .record_run import run
from data_pipeline.common import write_json


def preflight(config):
    dataset_dir = Path(config["dataset_dir"])
    info = json.loads((dataset_dir / "dataset_info.json").read_text(encoding="utf-8"))
    dataset_names = config["dataset"].split(",") + config.get("eval_dataset", "").split(",")
    paths = [str(dataset_dir / "dataset_info.json")]
    for name in filter(None, dataset_names):
        path = dataset_dir / info[name]["file_name"]
        values = json.loads(path.read_text(encoding="utf-8"))
        if not values:
            raise ValueError(f"Empty dataset: {name}")
        for row in values:
            for image in row.get("images", []):
                if not Path(image).is_file():
                    raise ValueError(f"Missing image in {name}")
                paths.append(image)
            if row["conversations"][0]["value"].count("<image>") != len(row.get("images", [])):
                raise ValueError(f"Image placeholder mismatch in {name}")
        paths.append(str(path))
    base = config["model_name_or_path"]
    if base.startswith("artifacts/") and not (Path(base) / "config.json").is_file():
        raise ValueError(f"Previous stage checkpoint missing: {base}")
    if Path(base).is_dir():
        paths.extend(str(p) for pattern in ("*.json", "*.safetensors") for p in Path(base).glob(pattern))
    destination = Path(config["output_dir"])
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Output exists; choose a new run directory, do not overwrite evidence")
    if config.get("deepspeed"):
        paths.append(config["deepspeed"])
    return sorted(set(paths))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=YAML_VALUE")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--timeout", type=float, default=21600)
    a = p.parse_args()
    config = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    for override in a.set:
        key, value = override.split("=", 1)
        if key not in config and key not in {"max_steps", "model_revision", "resume_from_checkpoint"}:
            raise ValueError(f"Unknown override key: {key}")
        config[key] = yaml.safe_load(value)
    inputs = preflight(config)
    if a.dry_run:
        print(yaml.safe_dump(config, sort_keys=False))
        print("CONFIGURATION VALIDATED ONLY; no training executed")
        return
    import torch
    import transformers
    if os.name == "nt" or not torch.cuda.is_available():
        raise RuntimeError("Training profile requires Linux CUDA; CPU tests are a separate evidence tier")
    if transformers.__version__ != "4.51.3":
        raise RuntimeError("Use the pinned training environment (transformers 4.51.3)")
    executable = shutil.which("llamafactory-cli")
    if executable is None:
        raise RuntimeError("Install requirements-train.txt in the isolated environment")
    if config.get("bf16") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured BF16 is not supported by this GPU")
    if not Path(config["model_name_or_path"]).is_dir():
        from huggingface_hub import HfApi
        config["model_revision"] = HfApi().model_info(config["model_name_or_path"],
                                      revision=config.get("model_revision", "main")).sha
    destination = Path("experiments/resolved_configs")
    destination.mkdir(parents=True, exist_ok=True)
    import uuid
    resolved = destination / f"{Path(a.config).stem}_{uuid.uuid4().hex[:8]}.json"
    write_json(resolved, config)
    if config.get("deepspeed"):
        os.environ["FORCE_TORCHRUN"] = "1"
    raise SystemExit(run([executable, "train", str(resolved)], Path(a.config).stem,
                         inputs=[str(resolved), *inputs], timeout=a.timeout))


if __name__ == "__main__":
    main()
