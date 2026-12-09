"""Merge any selected SFT/DPO adapter with its explicit base and record lineage."""
import argparse
import json
import shutil
import uuid
from pathlib import Path

from data_pipeline.common import write_json
from .record_run import run


def prepare_export(base, adapter, output):
    base, adapter, output = Path(base).resolve(), Path(adapter).resolve(), Path(output).resolve()
    if not (base / "config.json").is_file():
        raise ValueError("Base checkpoint config.json missing")
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError("Adapter adapter_config.json missing")
    if output.is_relative_to(base) or output.is_relative_to(adapter):
        raise ValueError("Export output must not be inside base or adapter")
    if output.exists():
        raise ValueError("Export output already exists; use a fresh directory")
    adapter_info = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    expected_base = adapter_info.get("base_model_name_or_path")
    # A moved base may have a different path; require explicit matching lineage
    # rather than silently merge a DPO adapter into an earlier Stage 1 model.
    if expected_base and Path(expected_base).exists() and Path(expected_base).resolve() != base:
        raise ValueError(f"Adapter records a different base: {expected_base}")
    config = {"model_name_or_path": str(base), "adapter_name_or_path": str(adapter),
              "template": "qwen2_vl", "finetuning_type": "lora", "export_dir": str(output),
              "export_size": 2, "export_device": "cpu", "export_legacy_format": False}
    inputs = [str(path) for directory in (base, adapter) for pattern in ("*.json", "*.safetensors")
              for path in directory.glob(pattern)]
    return config, inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    config, inputs = prepare_export(a.base, a.adapter, a.output)
    if a.dry_run:
        print(json.dumps(config, indent=2))
        print("EXPORT CONFIG ONLY; no weights loaded or merged")
        return
    executable = shutil.which("llamafactory-cli")
    if executable is None:
        raise RuntimeError("Install pinned LLaMA-Factory in the isolated training environment")
    resolved = Path("experiments/resolved_configs") / f"export_{uuid.uuid4().hex[:8]}.json"
    write_json(resolved, config)
    raise SystemExit(run([executable, "export", str(resolved)], "export-" + Path(a.output).name,
                         inputs=[str(resolved), *inputs], timeout=3600))


if __name__ == "__main__":
    main()
