# Pinned LLaMA-Factory preprocessing audit, CPU only

The real upstream v0.9.3 ShareGPT converter, `qwen2_vl` template,
multimodal plugin and `SupervisedDatasetProcessor` ran on 18 frozen
train/validation records. Every image token and prompt token was masked;
the untruncated supervised sequence exactly equalled the actual answer plus
`<|im_end|>\n`. No sequence was truncated at cutoff 2,048. The nine training
examples also matched the previously recorded complete processor input lengths.

| Split/source | Records | Input tokens | Supervised tokens | Visual tokens |
| --- | ---: | ---: | ---: | ---: |
| Train/domain | 3 | 1,124 | 22 | 971 |
| Train/general | 3 | 1,555 | 508 | 954 |
| Train/text | 3 | 1,325 | 931 | 0 |
| Validation/domain | 3 | 752 | 15 | 645 |
| Validation/general | 3 | 1,276 | 339 | 848 |
| Validation/text | 3 | 752 | 498 | 0 |

These are intentionally selected diagnostic samples: the three largest prior
input costs per training source, and stable IDs for validation without prior
costs. They are **not** population estimates. In these training examples the
supervised/input fractions differ substantially (domain 1.96%, general 32.67%,
text 70.26%). An input-token 60/20/20 mixture therefore cannot be described as
a supervised-token 60/20/20 mixture. At that point full-pool and A/B mixture
budgets were unaudited; the follow-up below now records them separately.

Evidence: [aggregate and per-record hashes](2026-12-12-lf-preprocessing-sample.json),
[successful raw log](runs/20261212T015514Z_8057d997/output.log),
[run manifest](runs/20261212T015514Z_8057d997/manifest.json).
The first attempt failed because an absolute module path was compared to a
relative source root; resolving the source root fixed this audit harness bug.
Its [failure log](runs/20261212T015453Z_a161d8cf/output.log) remains recorded with
local paths redacted; the manifest records both original and published hashes.

A separate deliberate **cutoff=128 negative control** reused one record per
training source without modifying the frozen data. All three sequences were
truncated and both image examples lost visual tokens. The audit saved its report
then exited 1, preventing a truncated image span from being treated as ready to
train. This is a deliberately invalid budget, not a failure of the 2,048-token
sample audit. See the [negative report](2026-12-12-lf-truncation-negative.json)
and [expected-failure log](runs/20261212T015625Z_cc4cd3ad/output.log).

Environment caveat: the historical `record_run` implementation enumerated all
visible distributions, so duplicate system-site-packages could overwrite the
resolved package version in its `packages` map (e.g. NumPy). The audit report's
`environment` uses package resolution and records NumPy **1.26.4**, Transformers
**4.51.3**, Torch **2.15.0**, PEFT **0.15.2**, Accelerate **1.7.0**. Do not infer a
clean environment recreation from the older manifest enumeration.

The source is the official [pinned upstream tree](https://github.com/hiyouga/LLaMA-Factory/tree/ca75f1edf3cb50343ed1c98605141c3e22075b5f).
The downloaded archive and every imported upstream Python module have SHA256
values in `configs/lf_preprocessing_sources.json`. The loader checks those files
before executing them under an isolated namespace. It skips upstream package
initializers that import the training stack; it does not patch the preprocessing
algorithms. Image pixel attributes are assigned explicitly as in upstream
`patch_processor`. The actual complete `get_dataset`/model loader/collator path
was **not** executed. No model weights, native video, DPO, forward pass, gradients,
optimizer, quality evaluation or GPU training were involved. Input assets and
answer text stay outside the public repository.

## Reproduce

Use the pinned processor environment plus `accelerate==1.7.0` and `peft==0.15.2`.
Extract the upstream source archive specified by the manifest to a local directory;
reuse the fixed Qwen processor/tokenizer snapshot (no weight download needed).

```text
python -m scripts.audit_preprocessing --lf-source /local/LLaMA-Factory \
  --model-path /local/Qwen2.5-VL-3B-Instruct-processor \
  --model-revision 66285546d2b821cf421d4f5eb2576359d3770cd3 \
  --input data/splits/real_three_source_20261209/train_counted.jsonl \
  --input data/splits/real_three_source_20261209/validation.jsonl \
  --per-source 3 --cutoff-len 2048 --output experiments/new-audit.json
```

Run through `scripts.record_run` to retain command, exit code, environment and
source hashes. `--per-source 0` requests all rows. Existing output is rejected.
The held-out test set stays locked.

## Full-pool follow-up and corrected cost version

The subsequent **full 1,083 training + 100 validation records** completed in
67.125 seconds under a hard 300-second subprocess limit. All 1,183 passed
assistant-only target equality, prompt/image masking and the 2,048 cutoff;
zero rows were truncated and the maximum length was 534. Test was not read.
See [full per-record report](2026-12-12-lf-preprocessing-full.json) and
[actual run](runs/20261212T015805Z_69f97008/manifest.json).

| Split/source | Records | LF input tokens | Supervised tokens |
| --- | ---: | ---: | ---: |
| Train/domain | 666 | 136,202 | 2,971 |
| Train/general | 96 | 44,643 | 11,623 |
| Train/text | 321 | 65,851 | 40,387 |
| **Train total** | **1,083** | **246,696** | **54,981** |
| Validation/domain | 54 | 12,172 | 256 |
| Validation/general | 14 | 6,335 | 1,651 |
| Validation/text | 32 | 6,750 | 4,259 |
| **Validation total** | **100** | **25,257** | **6,166** |

The full audit exposed a difference that the initial 18 samples missed:
**51 training records** (39 general, 12 domain) cost more through LF than through
the previously used direct Qwen processor. Increases are +22 tokens for 42 rows,
+15 for seven, and +12 for two: **1,053 additional input tokens** in total.
The previous 245,643 remains a real direct-processor result; the LF-path count
is 246,696, a separately versioned measurement.

The [reproducible image-grid probe](2026-12-12-lf-grid-probe.json) locates a concrete
cause: `llava:000000295853` is originally 423×640 pixels. Direct Qwen preprocessing
produces grid `[1,44,28]`, or 308 visual tokens. LF first regularizes the image
to 416×629 under its pixel budget; Qwen then produces `[1,44,30]`, or 330 visual
tokens. This accounts for that record's +22 exactly. See upstream
[`_preprocess_image` / Qwen `_get_mm_inputs`](https://github.com/hiyouga/LLaMA-Factory/blob/ca75f1edf3cb50343ed1c98605141c3e22075b5f/src/llamafactory/data/mm_plugin.py)
and [probe command](runs/20261212T020135Z_4d7d88ae/manifest.json). Equal model
revision and pixel-limit numbers alone do not prove equal image transforms.
The probe explains one case; the report retains all 51 affected IDs.

The original A/B ordered replacement draws were then **recounted, not changed**,
using each audited ID's actual LF cost. Input source hashes and old manifest
budgets were checked before aggregation; repeated draws retain multiplicity.
Cost version: `lf-v0.9.3-qwen2vl-262144-fullpool-20261212-v1`.

| Existing mixture | Old direct input | Actual LF input | Supervised tokens |
| --- | ---: | ---: | ---: |
| A, 4,902 domain draws | 1,000,083 | 1,001,676 | 21,810 |
| B, 4,361 mixed draws | 1,000,526 | 1,005,245 | 189,060 |

B's **LF input** shares domain/general/text are **59.793% / 20.302% / 19.904%**;
its **supervised** shares are **6.917% / 28.196% / 64.887%**. These describe frozen
existing draws, not model performance. Similar input budgets do not establish
equal supervision budgets. [Recount report](2026-12-12-lf-mixture-recount.json)
and [command/log](runs/20261212T020102Z_3cf8eb48/manifest.json) retain hashes.

Reproduce with `python -m scripts.summarize_audited_mixtures --help`.
Any resampling must explicitly choose its denominator, register a new data/cost
version and use new output paths. Neither frozen splits nor old mixed sequences
were overwritten. Training, gradients and collator/position-ID integration
remain unexecuted.

### New A/B draws using LF input costs

A separate local output directory `data/processed/lf_cost_v2_20261212` now holds
`train_lf_counted_v2.jsonl` plus **new** `pure.json` / `balanced.json`, their
provenance and manifests. The source's 1,083 IDs/order and all non-cost fields
were checked unchanged. Old counts are retained in each row as
`previous_processor_token_count`; LF input and supervised counts have separate
fields. The original split and old mixed files were not modified.

Using the existing sampler and seed 42 with the new **LF input** denominator:

| New LF-cost mixture | Draws | LF input | Supervised | LF input domain/general/text |
| --- | ---: | ---: | ---: | --- |
| A | 4,894 | 1,000,206 | 21,778 | 100/0/0% |
| B | 4,348 | 1,000,489 | 188,087 | 59.978/20.023/19.999% |

See [v2 sampling report](2026-12-12-lf-mixture-v2.json) and
[recorded command](runs/20261212T020408Z_37fa8d8a/manifest.json).
`scripts.version_audited_mixtures` refuses an existing destination, checks the
frozen source/audit hashes and reuses the existing sampler. These are new
sampling results, not training outcomes or equal-supervision experiments.

The new local directory was subsequently completed with alignment examples,
validation and the dataset registry from the same frozen split. Materialization
passed in [run 020532](runs/20261212T020532Z_7684fce8/manifest.json), followed by
[Stage1 configuration-only preflight](runs/20261212T020557Z_eb7f111e/manifest.json).
The resolved preflight explicitly selects `data/processed/lf_cost_v2_20261212`;
no model was loaded and no checkpoint was created. Final CPU regression is
**65 passed, 1 skipped** (Windows symlink privilege), with Ruff passing;
[test log](runs/20261212T020532Z_5545fcb5/output.log).
