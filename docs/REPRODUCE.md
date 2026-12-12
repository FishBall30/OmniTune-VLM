# 从 CPU 工程验证到真实 GPU 训练

本指南列出可执行入口与尚未完成的前提，不能把未运行的命令当作实验结果。最初复现基线为 LLaMA-Factory v0.9.3 / Transformers 4.51.3 / Python 3.11，官方版本与本项目依赖可能老于当前最新版，目的是固定行为，后续升级需重新验证。当前执行记录在 `experiments/README.md`。

## 1. 本地可立即复跑

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-exercises.txt --index-url https://download.pytorch.org/whl/cpu
python -m ruff check data_pipeline scripts eval tests exercises
python -m scripts.record_run --label cpu-tests -- python -m pytest -q
python -m scripts.record_run --label synthetic-integration -- python -m scripts.smoke
```

合成图像是随机纹理，用于验证文件/去重/分组/采样/编码通路；其固定 `token_count=100` 是测试成本而非处理器输出。它不进入真实数据集，不能用于报告多模态模型效果。

真实数据下载使用独立环境并安装 `python -m pip install -r requirements-data.txt`。2026-12-09 实测发现 `datasets==3.6.0` 自动解析到较新 PyArrow 时可出现 NumPy ABI 运行错误，而 `pip check` 仍不报告冲突；因此固定已验证的 PyArrow 20.0.0、Pandas 2.2.3、Hugging Face Hub 0.31.4。失败日志保留，安装成功不等于运行成功。

CPU processor 计数另装 `python -m pip install -r requirements-processor.txt`，并先按平台安装相互匹配的 `torch/torchvision`。本次实际计数环境继承本机 `torch==2.15.0+cpu / torchvision==0.29.2+cpu`，使用 `transformers==4.51.3 / tokenizers==0.21.1`；这是运行记录，不代表这些组件已在全新 Linux 环境重新安装验收。CI 的基础模块使用独立的 Torch 2.6.0 profile。两种环境不可混称同一环境；计数只加载模型 processor/config/tokenizer，不下载权重。

## 2. 接入 Linux GPU 后先做环境检查

总预算上限 120 元。先核对已消费金额、实例实时单价、存储/网络费用与剩余额度；API reserve 默认 0，不启动收费 Recaption。不要把原规划的估算单价当作当前报价。不要自动购买或续费实例。

```bash
python3.11 -m venv .venv-train
source .venv-train/bin/activate
bash scripts/bootstrap_train.sh
python -m scripts.preflight --budget-cny 120 --hourly-cny ACTUAL_QUOTE
```

把 `ACTUAL_QUOTE` 替换成实际人民币/小时数值，并将 `--budget-cny` 替换成扣除已支出后的余额。脚本以 RTX 4090 / CUDA 12.4 作为候选环境，**不能直接用在 RTX 5070 Ti 等 Blackwell GPU**。本机 Windows 的 CPU Torch 不满足它。第一次 CUDA 操作、模型加载、单步反向必须现场验证；24GB 是否足够由实测决定。不要对 NCCL 无条件设置禁用 P2P；先检查日志、拓扑与通信测试。

## 3. 准备真实输入与许可记录

统一 JSONL schema：

```json
{"id":"unique-question-id","source":"domain","group_id":"stable-image-or-video-id","prompt":"question","response":"verified answer","images":["/absolute/local/path.png"]}
```

`source` 只用 `domain/general/text`；同一资产不同问答的 `group_id` 相同。真实来源、原始 split、版本 SHA、许可证、标注人/方法在额外字段保留。图片与模型不会被推送。ChartQA 卡列 GPL-3.0，GSM8K 列 MIT；还须核查底层图像权利。Qwen2.5-VL-3B 官方 LICENSE 是 **Qwen Research License，非商业研究/评估许可**；不能因本仓库 Apache-2.0 就将权重称为 Apache。

```bash
python -m data_pipeline.download_slices chartqa data/raw/chartqa --limit 800
python -m data_pipeline.download_slices gsm8k data/raw/gsm8k --limit 400
python -m data_pipeline.import_llava /path/llava_annotations.json /path/coco_images data/raw/general.jsonl --limit 400
python -m data_pipeline.clean_image_text data/raw/chartqa/records.jsonl data/raw/domain_clean.jsonl
python -m data_pipeline.clean_image_text data/raw/general.jsonl data/raw/general_clean.jsonl
```

LLaVA 注释和 COCO 图像需要先按其原始来源合法取得；导入器明确只取首轮问答。视频也需提供授权资产与人工核验答案，不能从下载网页随意抓视频。每段可执行：

```bash
python -m data_pipeline.process_video /path/video.mp4 data/raw/video_001.jsonl --prompt "What changed between the first and last frames?" --response "MANUALLY_VERIFIED_ANSWER" --max-frames 12
```

`MANUALLY_VERIFIED_ANSWER` 必须改为该视频的实际答案。输出为多图时间戳表示。完成 100–200 段真实短视频是原规划目标，目前未完成。场景变化检测不保证捕获细微动作；检查采样后的帧与原视频，必要时提高 scan-fps 并保留 token budget。

可选 CLIP：为清洗命令传 `--clip-model /path/to/clip-vit-base-patch32`。不传时 manifest 明确 `clip_filter_executed=false`。图表问答含数字，CLIP cosine 不能充当 OCR/答案正确性。可选 `data_pipeline.recaption` 需要显式 API endpoint/model/env key；当前预算未接入，勿运行收费调用。它只写待审核候选，绝不自动替换 ground truth。

## 4. 划分、测量与混合

```bash
python -m data_pipeline.combine data/raw/all.jsonl data/raw/domain_clean.jsonl data/raw/general_clean.jsonl data/raw/gsm8k/records.jsonl data/raw/video_001.jsonl
python -m data_pipeline.mix_dataset split data/raw/all.jsonl data/splits --test-size 150 --validation-size 100
python -m data_pipeline.count_tokens data/splits/train.jsonl data/splits/train_counted.jsonl --model /path/to/Qwen2.5-VL-3B-Instruct --max-pixels 262144 --cutoff-len 2048
python -m scripts.materialize data/splits data/processed
python -m data_pipeline.mix_dataset mix data/splits/train_counted.jsonl configs/data_mix_pure.yaml data/processed/pure.json
python -m data_pipeline.mix_dataset mix data/splits/train_counted.jsonl configs/data_mix_balanced.yaml data/processed/balanced.json
```

以上 combine 命令只示范 1 段视频，实际显式追加全部合格视频 JSONL。分组粒度可能导致 holdout 数量超过请求的 150/100，宁可多留整组也不拆组。检查 `split_manifest.json` 中每类覆盖是否充足；如果某类缺失，先在模型训练之前调整预注册分层划分方案。不得观察测试模型表现后再选 split。当前自动 split 是随机连通分量划分，**不是保证每个来源覆盖的分层抽样**。

`count_tokens` 记录 processor 完整输入长度，超 cutoff 记录写入 excluded 审计。它不是 LLaMA-Factory 模板完成后的 supervised Token 统计，实际比例还应由训练预处理审计复核。两个实验保持相同 token 总预算、训练种子、阶段起点和优化器设置；样本数可能不同，实际 step/epoch 与监督 Token 总量也必须报告。不能在不说明训练算力差异时声称严格等计算量消融。

无需模型权重的上游预处理审计现已提供：`python -m scripts.audit_preprocessing --help`。它校验固定LF源码SHA后实际执行converter/template/mm_plugin/SFT processor，记录完整与截断后的输入/监督Token及视觉Token保留情况；已有1,083训练+100验证全量审计、128长度负对照、栅格差异探针与旧A/B监督预算重算，见[审计复现步骤](../experiments/2026-12-12-lf-preprocessing.md)。该入口不代替GPU上的`audit_training`、collator/位置ID和1步前反向验收。旧HF成本和LF成本不能混作同一数据版本，重新混合须用新输出路径。

## 5. 先审计，再跑单步，再扩大

本机已经产出真实小切片：`data/splits/real_three_source_20261209` 和 `data/processed/real_three_source_20261209`，它们在 Git 忽略范围内，不会随 clone 下载。2026-12-09 已通过下列真实资产路径与配置预检（不加载模型、不训练）：

```bash
python -m scripts.train configs/stage1_align.yaml --set dataset_dir=data/processed/real_three_source_20261209 --set model_revision=66285546d2b821cf421d4f5eb2576359d3770cd3 --dry-run
```

后续阶段也显式传入同一 `dataset_dir`。迁移到 Linux 时，JSON 中的 Windows 图像绝对路径必须映射至实际目标目录，并重验原始资产哈希、记录 ID 和分区交集；不能把本机 dry-run 通过当作远端路径或训练已通过。三源分区已冻结，之前的两源分区只是中间处理记录，不能用于后续对照。

### Windows 数据如何迁移到 Linux 而不重新划分

`data_pipeline.relocate_assets` 分成源端 manifest 和目标端校验两步。它只重写 `images` 路径，保留所有其他字段、JSONL行序和图像次序；不重新划分或重新标注。先在源端生成**私有**清单（含原本机路径，不上传公开 Git）：

```powershell
python -m data_pipeline.relocate_assets manifest data/splits/real_three_source_20261209 --old-root "$PWD/data/raw" --output data/processed/transfer_manifest.json --file train.jsonl --file validation.jsonl --file test.jsonl --file train_counted.jsonl
```

将输入 JSONL、私有清单和所引用的原始资产经已授权渠道复制到目标主机，资产须保留相对 `data/raw` 的目录结构。此工具本身不联网、不 SSH、不上传数据。在 Linux 上使用实际目标路径，例如：

```bash
python -m data_pipeline.relocate_assets relocate /srv/omnitune/incoming_splits --manifest /srv/omnitune/transfer_manifest.json --new-root /srv/omnitune/raw --output-dir /srv/omnitune/relocated_splits
python -m scripts.materialize /srv/omnitune/relocated_splits data/processed/relocated
```

所有被引用资产的 SHA256、字节数和源 JSONL 哈希必须与源端清单一致；越界路径、指向根外的符号链接、缺资产、坏哈希、旧输出目录都会失败。若在同一台机器验证复制，可加 `--copy-assets`；目标资产目录也必须全新且位于原资产根之外。检查失败保留已有证据，换新目录重试，不用覆盖开关。

2026-12-10 已在本机将 **933 个资产、44,295,166 字节**复制到全新目录，冻结 train/validation/test 仍为 **1,083/100/150**；附带的 `train_counted.jsonl` 是同一训练集的计数版本，不是新增1,083条独立数据。原文件字节与非路径字段、顺序均保持，见 [实际迁移记录](../experiments/2026-12-10-data-relocation.json)。Windows 源路径的跨平台解释有回归测试；尚未在远端 Linux/GPU 主机实跑。迁移后的 processor/训练模板仍需独立核验，不能把资产哈希一致写成训练已经通过。

```bash
python -m scripts.train configs/stage1_align.yaml --dry-run
python -m scripts.record_run --label stage1-audit -- python -m scripts.audit_training configs/stage1_align.yaml experiments/stage1-audit.json
bash scripts/run_stage1.sh --set max_steps=1 --set output_dir=artifacts/stage1_smoke
bash scripts/run_stage1.sh
bash scripts/run_stage2.sh pure
bash scripts/run_stage2.sh balanced
```

`stage1-audit.json` 应只有 visual.merger 可训练，抽样 labels 里应只见 assistant 回复。审计代码按上游 API 编写，但尚未在安装完 LF 的 GPU 主机执行；接口/显存错误也必须留日志。Stage 1 用 1e-5 对已有 merger 做域适配，原规划 1e-3 随机 Connector 对齐叙述不适合现成 Instruct checkpoint。单卡 ZeRO-2 不会凭空获得数据并行切分收益。

若 OOM，记录失败命令、GPU、样本与长度，再从像素预算/序列长度/batch 修改一个因素并用新 output_dir 复跑。不自动丢掉造成失败的 test 样本。训练后保存 `trainer_log.jsonl`、曲线和 adapter/checkpoint hashes；manifest 不含 GPU peak 时，不能以 nvidia-smi 总显存代替实测峰值。

## 6. 选定 SFT 与 DPO

只能用 validation 选择 A/B；不预先假定 B 获胜。两个 SFT 都从同一 Stage 1 开始。通用导出器要求显式提供 base、adapter、output，并记录输入权重哈希；不覆盖已有目录。先导出两组供验证：

```bash
bash scripts/export_sft.sh pure artifacts/stage2_pure_merged
bash scripts/export_sft.sh balanced artifacts/stage2_balanced_merged
```

验证后将 `SELECTED_VARIANT` 设为实际选中的 `pure` 或 `balanced`，记录选择依据，再执行：

```bash
bash scripts/export_sft.sh "$SELECTED_VARIANT" artifacts/stage2_selected_merged
python -m data_pipeline.generate_dpo_candidates data/splits/train.jsonl data/raw/dpo --model artifacts/stage2_selected_merged --limit 50 --num-candidates 5 --seed 42 --temperature 0.7
```

检查每个原图和问答，将正确选择写入 candidates_to_review.jsonl；只有真正核实后填 `review_status=approved`、reviewer 与 evidence。模糊图的回答可能仍然正确；原图模型输出也可能错误，不可自动按来源决定偏好。

上例最多产生 50 个源问题 × 5 个采样候选，**不是已经获得250对合格偏好**。`chosen` 初始为原图 policy 采样，`reference_annotation` 保留原数据标注供审阅；两者都不是自动正确。每个源问题的 RNG 种子由基础种子与 source ID 派生，原图与模糊图共享对应种子，并记录模型/参数/候选索引/错误。真实多候选调用显式设置温度和 `num_return_sequences`；默认评测仍为 greedy。每个问题最多导出一对偏好，人工需要从候选中选择；若要最终250个不同问题，须扩展真实审核范围，不能把5次采样当作5个独立任务。该编排已经单位测试，真实模型候选生成未执行。

```bash
python -m data_pipeline.build_dpo_pairs data/raw/dpo/candidates_to_review.jsonl data/processed/dpo.json --held-out data/splits/validation.jsonl data/splits/test.jsonl
bash scripts/run_stage3_dpo.sh --set max_steps=1 --set output_dir=artifacts/stage3_smoke
bash scripts/run_stage3_dpo.sh
```

原图是 chosen/rejected 共同条件。使用合并的 SFT 作为新 LoRA 基座，关闭 adapter 时 reference 就是 SFT，不会错误回到 Stage 1。`rewards/accuracies` 是偏好训练诊断，不以 >0.7 当作幻觉治理验收条件。至少人工比较 10 个独立 holdout case，保留成功与失败；当前这些步骤均未运行。

## 7. 本地与 VLMEvalKit 分别评估

为每个模型导出完整 merged checkpoint。DPO 必须使用实际 SFT base，不能拿 stage1 base 合并 DPO adapter：

```bash
python -m scripts.export_model --base artifacts/stage2_selected_merged --adapter artifacts/stage3_dpo --output artifacts/stage3_merged
```

```bash
python -m scripts.record_run --label baseline-local-eval -- python -m eval.predict data/splits/test.jsonl artifacts/baseline_predictions.jsonl --model /path/to/Qwen2.5-VL-3B-Instruct
python -m eval.eval_summary data/splits/test.jsonl artifacts/baseline_predictions.jsonl artifacts/baseline_metrics.json
```

对 A/B/DPO 使用相同 gold IDs、图像预算、prompt 与生成长度。所有 processor 调用共用保序消息转换，使 `<image>` 与时间戳/问题文本的交错顺序匹配训练输入。GSM8K 保留完整推导作为 SFT response，评估采用 `gsm8k_final`：解析 gold 的 `####` 最终值，接受预测的纯数字、明确 final answer 或 boxed 答案；不盲取推导中的最后一个数字。解析失败计错并保留原预测。该本地严格协议不冒充官方 GSM8K evaluator。Wilson 区间假设样本独立；一图多问的总体推断需要 group bootstrap。

VLMEvalKit 使用独立评估环境，固定 checkout，**不要在训练环境里 pip install -e 最新评估库导致依赖漂移**：

```bash
git clone https://github.com/open-compass/VLMEvalKit.git /path/VLMEvalKit
git -C /path/VLMEvalKit checkout 62727b778d2d6a9e58a89264ce666493e912d455
# 在独立 eval venv 按该版本官方说明安装；完成 pip check 后保存 pip freeze。
export VLMEVAL_ROOT=/path/VLMEvalKit
python -m scripts.vlmeval_config /path/merged_checkpoint configs/vlmeval_local.json --alias ExpB
python -m scripts.record_run --label vlmeval-ExpB --input configs/vlmeval_local.json -- python /path/VLMEvalKit/run.py --config configs/vlmeval_local.json --work-dir artifacts/vlmeval --verbose
```

这是官方 POPE 完整集配置，不会伪称已做 150 条切片。若改为轻量子集，必须固定并保存 ID 列表、评测代码与样本量，明确“subset”；对外不能与完整榜单直接比较。不要设置收费 judge key，除非预算与调用范围已明确获准。vLLM TTFT/吞吐对比归入配套 OmniAgent-Studio 的部署实测；本仓库 `predict.py` 的 serial end-to-end latency **不是 TTFT**。

## 8. 真正的验收清单

- CPU checks 与 synthetic integration 已有本机证据；Linux/CI/Docker 状态分别核查。
- 真实数据规模、来源、许可、去重、分区、模型revision、processor长度与 supervised labels 均有记录。
- Stage 1、A、B、DPO 各有实际 command/exit code/trainer logs/checkpoint；DPO有真实人工审核偏好对。
- 同一独立测试集的 Baseline/A/B/DPO 结果、失败分母、切片样本量与不确定性保留。
- GPU OOM/步速/显存、可选双卡 ZeRO 对比和 vLLM 性能若没跑，明确填“未运行”。
- 每天提交当天真实完成的改动与证据；没有结果不制造空 commit 或回填时间。
