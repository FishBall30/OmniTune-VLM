# OmniTune-VLM

[中文](README.md) · [Reproduction guide](docs/REPRODUCE.md) · [Evidence](experiments/README.md)

An auditable interview preparation project for multimodal data processing and staged Qwen2.5-VL adaptation. The repository provides image filtering, scene-aware video frames, connected asset-group splits, token-cost mixtures, reviewed preference pairs, LLaMA-Factory launchers and evaluation tooling.

**Verified:** CPU tests and synthetic data-pipeline integration. **Not yet verified:** 3B training, GPU memory/runtime, mixture quality gains, DPO effectiveness, official VLMEvalKit scores or vLLM performance. No synthetic result is presented as model evaluation.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m scripts.smoke
```

Install CPU PyTorch to run all tests including `exercises/`. Training targets a separate Python 3.11 Linux / RTX 4090 environment, with pinned LLaMA-Factory commit and dependencies. `scripts/bootstrap_train.sh` is not a suitable CUDA profile for RTX 50-series GPUs.

Stage 1 adapts the **already trained** merger with a small learning rate. Both mixture experiments start from the same Stage 1 checkpoint. The selected SFT adapter is merged before DPO so the reference policy represents the SFT policy. The 100% versus 60/20/20 mixes are hypotheses, not guaranteed best practices.

Records sharing assets or near-duplicate clusters stay in one split. Validation and final test records are isolated before sampling. Processor-expanded input-token budgets are reported separately from supervised response tokens. Video is represented as timestamped images, not native video temporal M-RoPE.

`scripts.record_run` preserves real commands, timestamps, exit codes, package versions, Git state and SHA256 hashes. Failed runs remain failed. `eval.eval_summary` refuses missing predictions and separates local scoring from official benchmarks. Human approval and visible evidence are required for DPO pairs; degraded-image outputs are not automatically negative.

Original code is Apache-2.0. Model and dataset licenses remain separate. Do not redistribute weights, private data, keys or third-party images through Git. The project uses AI-assisted implementation; personal interview claims should reflect work actually understood and reproduced.
