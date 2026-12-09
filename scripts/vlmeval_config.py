"""Create an upstream VLMEvalKit JSON config for one local merged Qwen checkpoint."""
import argparse
from pathlib import Path

from data_pipeline.common import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("output")
    p.add_argument("--alias", default="OmniTune")
    a = p.parse_args()
    if not (Path(a.model) / "config.json").is_file():
        raise ValueError("Provide a local merged checkpoint with config.json")
    write_json(a.output, {"model": {a.alias: {"class": "Qwen2VLChat", "model_path": str(Path(a.model).resolve()),
               "min_pixels": 3136, "max_pixels": 262144, "max_new_tokens": 256, "do_sample": False}},
               "data": {"POPE": {"class": "ImageYORNDataset", "dataset": "POPE"}}})


if __name__ == "__main__":
    main()
