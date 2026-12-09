"""Inspect GPU/resource prerequisites; no model download or paid resource action."""
import argparse
import importlib.metadata
import platform
import shutil

from data_pipeline.common import write_json
from .record_run import capture


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="experiments/preflight.json")
    p.add_argument("--budget-cny", type=float, default=120)
    p.add_argument("--hourly-cny", type=float, help="Actual current quote from provider; never guessed")
    p.add_argument("--api-reserve-cny", type=float, default=0)
    a = p.parse_args()
    import torch
    packages = {}
    for package in ("torch", "transformers", "llamafactory", "deepspeed", "peft"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    blockers = []
    if platform.system() != "Linux":
        blockers.append("Pinned DeepSpeed profile requires Linux")
    if not torch.cuda.is_available():
        blockers.append("Current PyTorch cannot use CUDA")
    for package in ("llamafactory", "deepspeed"):
        if packages[package] is None:
            blockers.append(f"Missing {package}")
    if a.hourly_cny is not None and a.hourly_cny <= 0:
        raise ValueError("Hourly price must be positive")
    if a.budget_cny < a.api_reserve_cny or a.api_reserve_cny < 0:
        raise ValueError("Invalid budget/reserve")
    result = {"platform": platform.platform(), "packages": packages, "blockers": blockers,
              "gpu": capture(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"]),
              "disk_free_gib": shutil.disk_usage(".").free / 2**30,
              "budget_cny": a.budget_cny, "api_reserve_cny": a.api_reserve_cny,
              "hourly_quote_cny": a.hourly_cny,
              "max_gpu_hours": None if not a.hourly_cny else (a.budget_cny - a.api_reserve_cny) / a.hourly_cny,
              "status": "blocked" if blockers else "prerequisites_present_not_training_verified"}
    write_json(a.output, result)
    print(result)


if __name__ == "__main__":
    main()
