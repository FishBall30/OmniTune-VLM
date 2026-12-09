"""Inspect actual LF trainable parameters and post-template supervised labels.

Run in the pinned GPU environment before the first one-step training smoke.
"""
import argparse
from pathlib import Path

import yaml

from data_pipeline.common import write_json


def main():
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_model, load_tokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("output")
    a = p.parse_args()
    config = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if config["stage"] != "sft":
        raise ValueError("This audit handles SFT; DPO requires pairwise chosen/rejected label inspection")
    config.pop("deepspeed", None)
    config["max_samples"] = 8
    config["report_to"] = "none"
    model_args, data_args, training_args, finetuning_args, _ = get_train_args(config)
    tokenizers = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizers["tokenizer"], data_args)
    datasets = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizers)
    model = load_model(tokenizers["tokenizer"], model_args, finetuning_args, True)
    trainable = {name: param.numel() for name, param in model.named_parameters() if param.requires_grad}
    if not trainable:
        raise ValueError("No trainable parameters")
    if config.get("freeze_language_model") and any("visual.merger" not in name for name in trainable):
        raise ValueError("Stage 1 trainable parameters extend beyond the intended merger")
    samples = []
    for row in datasets["train_dataset"]:
        labels = row["labels"]
        supervised = sum(label != -100 for label in labels)
        if supervised == 0:
            raise ValueError("All labels masked; sample cannot train")
        samples.append({"input_tokens": len(row["input_ids"]), "supervised_tokens": supervised,
                        "supervised_text": tokenizers["tokenizer"].decode([label for label in labels if label != -100])})
    write_json(a.output, {"trainable_names_and_counts": trainable, "trainable_total": sum(trainable.values()),
                         "sample_label_audit": samples, "training_executed": False,
                         "scope": "first 8 examples; DeepSpeed removed only for inspection"})


if __name__ == "__main__":
    main()
