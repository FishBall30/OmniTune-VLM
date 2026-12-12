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
| 2026-12-09 real data | [results](2026-12-09-real-data-results.json), [source review](2026-12-09-real-data-source-review.json) | 1,333 records; split 1,083 / 100 / 150; all training records counted by the actual processor | No model weights or training; 133/400 planned general images obtained |
| 2026-12-09 real mixtures | [pure log](runs/20261209T034526Z_2b886966/output.log), [balanced log](runs/20261209T034527Z_d9ffbcd9/output.log) | A: 1,000,083 input tokens; B: 1,000,526 input tokens, 59.981% / 20.021% / 19.998% | Replacement sampling; not assistant-only supervised-token equality or model quality |
| 2026-12-09 dependency failure | [failed run](runs/20261209T033439Z_760e62cb/output.log) | NumPy/PyArrow runtime ABI failure preserved; pinned isolated data environment succeeded | pip metadata checks do not test ABI execution |
| 2026-12-09 local GPU attempt | [resource gate](2026-12-09-local-gpu-attempt.json) | Stopped before installation: 0.397 GiB available RAM | No GPU operation, no weights downloaded |
| 2026-12-09 real Stage 1 input preflight | [log](runs/20261209T034831Z_e674da3b/output.log) | Existing real image paths, placeholders, dataset registry and configuration validated | Dry-run only; no model loaded or training executed |
| 2026-12-09 sampling regressions | [log](runs/20261209T035104Z_1a8729e5/output.log) | 46 total tests passed | Seeded multi-candidate plumbing and review gates; no model candidate generated |
| 2026-12-09 independent video pilot | [source and extraction](2026-12-09-real-video-pilot.json) | One approximately 60-second NASA visualization; 12 timestamped frames | Not live footage, not yet human-approved, not added to frozen training data |
| 2026-12-09 video budget | [actual processor costs](2026-12-09-video-token-budget.json) | 12 frames: 3,843 tokens, excluded at 2,048; 3 frames: 1,053 tokens, within limit | A length check, not evidence of answer quality; both versions unapproved for training |
| Stage 1 / Exp A / Exp B / DPO / VLMEvalKit | No run yet | Pending | Requires accessible Linux CUDA and the remaining data/review prerequisites |
| 2026-12-10 portable data | [relocation evidence](2026-12-10-data-relocation.json) | 933 assets / 44,295,166 bytes copied and verified; frozen 1,083 / 100 / 150 split unchanged | Local Windows copy; remote Linux transfer not performed |
| 2026-12-10 integrated relocation tests | [log](runs/20261210T003612Z_44fbd898/output.log) | 58 passed, 1 skipped | Windows symlink privilege unavailable; Linux CI exercises that case |
| 2026-12-12 upstream LF label audit | [results and scope](2026-12-12-lf-preprocessing.md) | 18 real train/validation rows passed assistant-only and visual-token masking; no truncation at 2,048 | Actual pinned preprocessing modules; no model, collator or training |
| 2026-12-12 cutoff negative control | [report](2026-12-12-lf-truncation-negative.json) | 3/3 truncated at deliberately invalid 128; 2/2 image rows lost visual tokens; exit 1 as expected | Diagnostic rejection, frozen data and production cutoff unchanged |
| 2026-12-12 full LF audit | [full report](2026-12-12-lf-preprocessing-full.json) | All 1,183 train/validation rows passed; training pool 246,696 LF input / 54,981 supervised tokens | Test locked; no weights, collator or model execution |
| 2026-12-12 frozen mixture recount | [recount](2026-12-12-lf-mixture-recount.json) | Old B draws have LF input shares 59.793/20.302/19.904%, supervised shares 6.917/28.196/64.887% | New cost version; old sequence and direct-HF results preserved |
| 2026-12-12 LF-cost A/B v2 | [new sampling report](2026-12-12-lf-mixture-v2.json) | New A input 1,000,206; B input 1,000,489 with shares 59.978/20.023/19.999% | Same frozen IDs/order before sampling; new local directory; no training |

Use `python -m scripts.record_run --label meaningful-name --input path/to/input -- command args...` to preserve a run. The manifest records the Git HEAD and dirty state before execution plus hashes of relevant source/config inputs. An uncommitted initial run is explicitly identifiable as such; the later commit may contain that evidence but must not retrospectively change its recorded source version. Review logs for secrets/private material before publishing. Never backdate commits or generate empty activity commits.

For GPU runs, additionally retain LLaMA-Factory `trainer_log.jsonl`, training curves, measured peak GPU memory, dataset manifests and model/adapter hashes. Do not select a mixture on the final test set. A DPO training reward margin does not itself demonstrate lower held-out hallucination.
