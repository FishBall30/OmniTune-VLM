# OmniTune-VLM

[English](README_EN.md) · [复现指南](docs/REPRODUCE.md) · [实验登记](experiments/README.md) · [Model Card](MODEL_CARD.md)

[![CPU checks](https://github.com/FishBall30/OmniTune-VLM/actions/workflows/ci.yml/badge.svg)](https://github.com/FishBall30/OmniTune-VLM/actions/workflows/ci.yml)

面向多模态算法面试的可审计工程项目：图文清洗、视频抽帧、按资产隔离数据、Token 配比消融、Qwen2.5-VL 阶段训练入口与偏好数据审核。**当前已验证的是 CPU 数据工程与基础模块；尚未执行 3B 模型训练、DPO 或公开基准，不能将脚本与合成测试描述成完成的模型实验。**

## 三行本地数据工程 Quickstart

在 Python 3.11/3.12 独立虚拟环境与仓库根目录执行：

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m scripts.smoke
```

另安装 CPU `torch` 后，`python -m pytest -q` 会同时运行 `exercises/` 中的手写 Attention/GQA/KV cache、CLIP/SigLIP、LoRA 和算法练习。完整 GPU 环境另见 [复现指南](docs/REPRODUCE.md)，不得把训练依赖混装进 vLLM 环境。

## 结构与实验假设

```mermaid
flowchart LR
  A[来源与版本登记] --> B[质量过滤 / pHash 资产分组]
  B --> C[按关联资产划分 train / validation / test]
  C --> D[冻结 test 与 validation]
  C --> E[测量处理器输入 Token / 配比]
  E --> F[Stage 1 已有 merger 域适配]
  F --> G[Stage 2 A: 100% domain]
  F --> H[Stage 2 B: 60/20/20]
  G --> I[validation 选择 / adapter 合并]
  H --> I
  I --> J[人工确认偏好对 / DPO]
  D --> K[最终配对评估 / 切片 / 失败项]
  J --> K
```

| 实验 | 起点 | 计划输入比例 | 状态与证据 |
| --- | --- | --- | --- |
| Baseline | 原始 Qwen2.5-VL-3B-Instruct | 无训练 | 未执行模型评估 |
| Stage 1 | 同一原始 checkpoint | 垂类训练分区 | 已有 merger 小学习率适配；未运行 |
| Exp A | 同一 Stage 1 checkpoint | 100% domain | 配置完成；未运行 |
| Exp B | 同一 Stage 1 checkpoint | 60% domain / 20% general / 20% text | 配置完成；未运行 |
| Stage 3 | 选定并合并的 Stage 2 checkpoint | 人工确认偏好对 | 数据审核与训练入口完成；未运行 |
| CPU integration | 合成资产，无模型 | 已知测试成本 60/20/20 | 真实通过；不是效果消融 |

固定配比是待检验的候选。`token_count` 表示处理器展开后的完整输入长度，不等同于 assistant-only loss 的监督 Token 数。训练端应再次核查模板、截断和 `labels != -100` 的占比。视频采用带时间戳的多图表示；当前管线没有声称保留 native video temporal M-RoPE。

可选 API 候选生成另装 `python -m pip install -r requirements-api.txt`；客户端入口不等于已运行 Recaption。实际调用前需核对端点、数据授权、请求上限与剩余预算，API Key 只从环境变量读取。

## 已实现的关键边界

- 同图不同问答保留，重复图像+问题去重；跨问题共享图像、视频、哈希与近重复关系组成连通分量后再划分，避免同资产泄漏。
- 清洗逐条保留接受/拒绝原因；CLIP `0.20` 和模糊阈值 `50` 可调整，未校准前不能当作普适质量标准。Recaption 仅产生候选，数字差异检查不能替代看图核实。
- 混合按样本或测量 Token 成本进行，有放回采样并报告真实比例、重复数和整样本超出预算的误差。
- DPO 只导出 `approved` 且有 reviewer/视觉证据的偏好对；候选来自训练集，原图是两种回答共同的条件，模糊图只用于诱发候选。
- 每次真实命令产生独立日志目录、开始/结束时间、退出码、环境版本、输入和源文件 SHA256。失败不会改写成成功。
- 评测必须覆盖全部 gold ID；推理失败计入分母；本地评估口径和 VLMEvalKit 官方结果分开保存。

## 当前真实验证

2026-12-12 使用固定上游 LLaMA-Factory 源码在 CPU 完成全部1,083训练+100验证样本预处理审计：assistant-only标签、视觉Token屏蔽与2,048长度检查通过；128长度负对照被正确拒绝。训练池实测 **246,696 LF输入Token / 54,981监督Token**；51条图片样本因LF预缩图路径不同，比旧直接HF计数增加1,053 Token。旧A/B序列按LF重算后，B输入比例为domain/general/text **59.793/20.302/19.904%**，监督比例为 **6.917/28.196/64.887%**。原245,643及59.981/20.021/19.998%属于旧直接HF处理器口径，未覆盖旧记录。见[全量标签审计、栅格根因与预算重算](experiments/2026-12-12-lf-preprocessing.md)。这不是collator/模型前向、效果消融或训练。

随后以同一冻结训练池、LF输入成本和seed42另建新A/B版本：A为1,000,206输入/21,778监督Token；B为1,000,489输入/188,087监督Token，输入比例**59.978/20.023/19.999%**。见[新采样版本与哈希](experiments/2026-12-12-lf-mixture-v2.json)。旧分区与混合序列保留，两组依然不是等监督Token预算。

2026-12-12最新本地回归 **65 passed / 1 skipped**（Windows无法创建符号链接），Ruff通过。新LF成本目录已补齐Stage1、validation与registry，并通过Stage1配置预检；没有加载模型、生成checkpoint或执行训练。见[最终测试日志](experiments/runs/20261212T020532Z_5545fcb5/output.log)。

2026-12-10 新增数据迁移实测：验证933个资产与44,295,166字节，保持分区、记录ID、非路径字段及图文顺序，原文件未修改；迁移后materialize和Stage 1 dry-run通过。当次本地回归 **58 passed / 1 skipped**；这是本机副本验证，实际远端Linux迁移和模型训练尚未执行。见[迁移证据](experiments/2026-12-10-data-relocation.json)及[复现命令](docs/REPRODUCE.md)。

**真实数据处理已执行：**取得 ChartQA 800 条、GSM8K 400 条、LLaVA 通用图文 133 条，共 1,333 条。最终按关联资产隔离为训练 1,083 / 验证 100 / 测试 150 条；训练记录全部通过真实 Qwen processor 计数，共 245,643 个完整输入 Token，无记录超过 2,048。A/B 混合文件已经生成：B 实际输入 Token 比例为 **59.981% / 20.021% / 19.998%**，有放回采样，1,083 个唯一训练记录扩为 4,361 条。它证明数据混合执行成功，**不证明训练收益**。通用图文只取得计划 400 张中的 133 张；首批/成功下载切片不代表完整数据分布，CLIP 过滤尚未执行。详情与哈希见 [真实数据记录](experiments/2026-12-09-real-data-results.json)。原始图像、问答与权重不上传仓库。

2026-12-09 在 Windows / Python 3.12.10 / PyTorch 2.15.0+cpu 环境：**46 项测试通过**，包括数据管线、视频真实编码/解码及 `exercises/`。回归覆盖复制文件跨分区泄漏、视频图文保序、GSM8K 最终数值判分、SFT/DPO 导出基座检查，以及多候选采样参数、种子、候选身份与人工审核门禁。Ruff 通过；60 条合成图像的清洗、独立划分、混合和合成视频抽帧集成运行通过。日志见 [experiments](experiments/README.md)。CI 状态以顶部实际运行链接为准；Docker 与 Linux GPU profile 尚未执行验证。

另有 [1条真实视频资产的独立试验](experiments/2026-12-09-real-video-pilot.json)：NASA 科学可视化动画实际抽取12帧，保留来源与资产哈希。标注仅由助手查看部分帧，未获人工训练批准，未混入上述冻结分区；原规划100–200段视频目标未完成。

该视频的 [真实长度预算对比](experiments/2026-12-09-video-token-budget.json) 中，12帧为 **3,843 Token**，超2,048被排除；0/24/60秒三帧候选为 **1,053 Token**。这证明帧预算会直接影响可接受输入长度；不证明三帧保留了任务所需全部信息，两版都尚未批准训练。

本机 GPU 是 RTX 5070 Ti Laptop 12227 MiB，但当前 PyTorch 是 CPU 构建；未安装 Linux DeepSpeed 环境。云端训练还需要可访问的 Linux GPU 主机。总预算上限 120 元，在取得实际报价后使用 `scripts.preflight --hourly-cny ...` 计算可用时长；仓库脚本不租用实例、不充值，也不默认调用收费 API。

本机 CUDA 试跑准备在可用系统 RAM 仅 **0.397 GiB** 时停止，尚未安装 CUDA Torch 或下载模型权重；约 11.7 GiB 空闲显存不能补足模型加载所需的主机内存。原始结果见 [资源门槛记录](experiments/2026-12-09-local-gpu-attempt.json)。BGE/CLIP 等小模型也可在 CPU 执行，但当前实测内存不足，尚未完成它们的质量验证。

## 面试时可以展示什么

现场运行 `pytest` / `scripts.smoke`，打开 group split 与 DPO 审核测试，解释数据泄漏、输入 Token 与监督 Token 的差异。已有真实 GPU 日志后才讲训练损失、显存、配比收益或 DPO 对比案例。项目包含 AI 辅助实现；应亲自复写核心模块、复跑命令并能解释代码后，再将个人掌握程度写入简历。

## 来源与许可

原创工程代码以 [Apache-2.0](LICENSE) 提供；数据、模型及其衍生物沿用各自条件，代码许可不会覆盖它们。模型与原始数据默认不入 Git。基础实现依据 [LLaMA-Factory v0.9.3](https://github.com/hiyouga/LLaMA-Factory/tree/ca75f1edf3cb50343ed1c98605141c3e22075b5f)、[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 与 [VLMEvalKit 固定版本](https://github.com/open-compass/VLMEvalKit/tree/62727b778d2d6a9e58a89264ce666493e912d455)。
