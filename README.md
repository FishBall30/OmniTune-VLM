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

2026-12-09 在 Windows / Python 3.12.10 / PyTorch 2.15.0+cpu 环境：**35 项测试通过**，包括数据管线、视频真实编码/解码及 `exercises/`。新增回归覆盖复制文件跨分区泄漏、视频图文保序、GSM8K 最终数值判分与任意 SFT/DPO adapter 的导出基座检查。Ruff 通过；60 条合成图像的清洗、独立划分、混合和合成视频抽帧集成运行通过。日志见 [experiments](experiments/README.md)。CI 状态以顶部实际运行链接为准；Docker 与 Linux GPU profile 尚未执行验证。

本机 GPU 是 RTX 5070 Ti Laptop 12227 MiB，但当前 PyTorch 是 CPU 构建；未安装 Linux DeepSpeed 环境。云端训练还需要可访问的 Linux GPU 主机。总预算上限 120 元，在取得实际报价后使用 `scripts.preflight --hourly-cny ...` 计算可用时长；仓库脚本不租用实例、不充值，也不默认调用收费 API。

## 面试时可以展示什么

现场运行 `pytest` / `scripts.smoke`，打开 group split 与 DPO 审核测试，解释数据泄漏、输入 Token 与监督 Token 的差异。已有真实 GPU 日志后才讲训练损失、显存、配比收益或 DPO 对比案例。项目包含 AI 辅助实现；应亲自复写核心模块、复跑命令并能解释代码后，再将个人掌握程度写入简历。

## 来源与许可

原创工程代码以 [Apache-2.0](LICENSE) 提供；数据、模型及其衍生物沿用各自条件，代码许可不会覆盖它们。模型与原始数据默认不入 Git。基础实现依据 [LLaMA-Factory v0.9.3](https://github.com/hiyouga/LLaMA-Factory/tree/ca75f1edf3cb50343ed1c98605141c3e22075b5f)、[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) 与 [VLMEvalKit 固定版本](https://github.com/open-compass/VLMEvalKit/tree/62727b778d2d6a9e58a89264ce666493e912d455)。
