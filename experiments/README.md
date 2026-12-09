# Experiment ledger

Only completed commands belong in the observed-results column. A prepared configuration is not a training result.

| Run | Evidence | Observed result | Scope |
| --- | --- | --- | --- |
| 2026-12-09 CPU tests | [manifest](runs/20261209T032307Z_22027559/manifest.json), [log](runs/20261209T032307Z_22027559/output.log) | 31 passed | Data pipeline and exercises; no GPU model |
| 2026-12-09 asset leakage regression | [manifest](runs/20261209T032803Z_f7d8bb67/manifest.json), [log](runs/20261209T032803Z_f7d8bb67/output.log) | 32 passed | Content-hash grouping across copied filenames |
| 2026-12-09 review regressions | [manifest](runs/20261209T032939Z_062e8e42/manifest.json), [log](runs/20261209T032939Z_062e8e42/output.log) | 35 passed | Interleaved image/text order, GSM8K final-value scoring and SFT/DPO export lineage |
| 2026-12-09 synthetic integration | [manifest](runs/20261209T032311Z_cb657d39/manifest.json), [log](runs/20261209T032311Z_cb657d39/output.log) | 60 synthetic records cleaned; split 42/8/10; synthetic token-cost mixtures and 4 video frames | No VLM executed |
| 2026-12-09 integration after asset-group fix | [manifest](runs/20261209T033032Z_fdf40e26/manifest.json), [log](runs/20261209T033032Z_fdf40e26/output.log) | Passed | Same synthetic integration, final data-grouping code |
| 2026-12-09 environment | [preflight](2026-12-09-preflight.json) | Windows, CPU Torch, no DeepSpeed | GPU training blocked |
| Stage 1 / Exp A / Exp B / DPO / VLMEvalKit | No run yet | Pending | Requires real data and Linux CUDA |

Use `python -m scripts.record_run --label meaningful-name --input path/to/input -- command args...` to preserve a run. The manifest records the Git HEAD and dirty state before execution plus hashes of relevant source/config inputs. An uncommitted initial run is explicitly identifiable as such; the later commit may contain that evidence but must not retrospectively change its recorded source version. Review logs for secrets/private material before publishing. Never backdate commits or generate empty activity commits.

For GPU runs, additionally retain LLaMA-Factory `trainer_log.jsonl`, training curves, measured peak GPU memory, dataset manifests and model/adapter hashes. Do not select a mixture on the final test set. A DPO training reward margin does not itself demonstrate lower held-out hallucination.
