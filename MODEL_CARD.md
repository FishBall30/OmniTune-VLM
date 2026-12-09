# Model Card / Implementation Status

## Identity and intended use

OmniTune-VLM is currently an engineering repository, **not a released trained model**. The intended base is Qwen/Qwen2.5-VL-3B-Instruct, a pretrained image/video-language instruction model. Intended use is learning, reproducible experimentation and interview demonstration, not production decision making.

## Training design

Stage 1 updates its existing multimodal merger while freezing vision and language weights; this is domain adaptation, not initial random-projector alignment. Stage 2 compares LoRA rank 16 / alpha 32 on domain-only and 60/20/20 domain/general/text inputs. Both start from identical Stage 1 weights and use recorded seeds. Stage 3 uses a fresh LoRA adapter on the merged selected SFT policy; reference responses are evaluated with the adapter disabled.

Planned data include ChartQA, locally imported LLaVA/COCO instruction examples, text replay such as GSM8K, and authorized short video annotations. Data source/revision/license and conversion records must be retained. Final test and validation groups are isolated before mixing; pure text and general-image slices must be checked for adequate validation coverage. No real training dataset or model weights have yet been released here.

## Evaluation status

CPU unit/integration tests and a synthetic asset pipeline have run. Model quality, forgetting, hallucination reduction, GPU resource requirements, official benchmark scores and cross-hardware reproducibility have **not** been measured. Any future metrics must name checkpoint hash, dataset version/split, sample count, resolution/token budget, generation settings and failures.

## Hardware and limitations

The planned Linux RTX 4090 24GB profile is a starting configuration, not a measured memory guarantee. A 1-step smoke run and trainable-parameter audit precede longer runs. Local Windows has an RTX 5070 Ti Laptop 12GB but a CPU-only Torch installation. Native video temporal training, multi-node training and Stage 1.5 full-parameter continual pretraining are outside the verified scope. Fixed seeds do not guarantee bitwise reproducibility across hardware.

## Data/model licensing

Apache-2.0 covers original repository code only. Consult the exact base model [license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) before using or distributing derived weights. The Hugging Face ChartQA card lists GPL-3.0, and GSM8K lists MIT; consult original data terms and image rights as well. LLaVA annotations and underlying COCO images have separate provenance and conditions. Raw assets, weights and API credentials are excluded from Git.
