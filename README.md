# OPD 数学推理实验

当前全参数实验对照 OPSD、SFT 与 GRPO。三组均从同一份 Qwen3-1.7B-Base 权重开始，在 8 张 RTX 4090 上训练 20 步，共用一份训练题序。OPSD 教师使用每步更新前的学生参数，额外读取 DeepMath 的参考解。SFT 每题学习一条参考解，GRPO 每题采样八条回答并按最终答案给奖励。

## 模型和数据来源

| 用途 | 固定版本 | 本次用法 |
|---|---|---|
| 基座模型 | [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) | 三组独立初始化，全部参数参与更新 |
| 训练、验证与同域评测 | [zwhe99/DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K/tree/5cf055d1fe3d7a2eb19719ac020211469736ae44) | 从原始 103,022 行恢复难度 5–7 的归档划分。训练池 2,814 题，验证集 512 题，独立留出 50 题。另有 4 道训练池探针。参考解字段为 `r1_solution_1` |
| 外部测试 | [math-ai/aime24](https://huggingface.co/datasets/math-ai/aime24/tree/83a7f387baaa524a8bda0022eac0541582297103) | 全部 30 题，仅用于评测 |

每组按 seed 42 生成的相同顺序训练，每步 8 题，共 160 道不同题。能力评测在第 0、5、10、20 步进行，分别对 DeepMath 留出 50 题和 AIME24 的每道题采样 12 次，报告所有回答的平均正确率。两套数据每个检查点分别产生 600 和 360 条回答。采样温度为 0.7，top_p 为 0.95。

[实际训练题序](Rethinking-OPD-main/docs/full20/schedule.json) · [数据分片与划分 SHA-256](Rethinking-OPD-main/docs/full20/data_identity.json) · [基座权重 SHA-256](Rethinking-OPD-main/docs/full20/sft_base_reuse.json) · [三组对照审计](Rethinking-OPD-main/docs/full20/scientific_audit.json)

## 运行入口

从 `Rethinking-OPD-main/` 执行。准备数据需要联网下载固定版本的模型和 Parquet 分片，完整训练还需要八卡训练环境及独立的 vLLM 环境。用 `OPSD_VLLM_PYTHON` 指定 vLLM 的 Python 路径。

1. 只准备输入时，依次执行 `python -m opsd_full20.download`、`python -m opsd_full20.prepare`、`python -m opsd_full20.verify_splits`。可用上面的 SHA-256 对照本地划分。
2. 完整 OPSD 实验使用 `bash opsd_full20/run.sh`，包含输入准备、训练和评测。参数见 [OPSD 配置](Rethinking-OPD-main/opsd_full20/config.json)。
3. OPSD 产出就绪后，用 `python -m full20_comparison.run` 执行 SFT 和 GRPO 对照。两组共用 OPSD 的题序、冻结探针与基线评测。实际配置见 [SFT](Rethinking-OPD-main/docs/full20/sft_config.json) 和 [GRPO](Rethinking-OPD-main/docs/full20/grpo_config.json)。

模型权重、原始数据、检查点、逐条生成记录和大型离线报告保存在运行机器上。[OPSD 实验说明](Rethinking-OPD-main/opsd_full20/README_zh.md) 和 [三组对照说明](Rethinking-OPD-main/full20_comparison/README_zh.md) 中的运行产物路径供本地复查。

## 原始 OPD 脚本

`on_policy_distillation.sh` 的默认 actor 为 `model/DeepSeek-R1-Distill-Qwen-1.5B`，reward model 为 `model/JustRL-DeepSeek-1.5B`。默认训练文件为 `datasets/dapo-math-17k.parquet`，测试文件为 `datasets/test_data/` 下 AIME25、AMC23、AIME24 各自的 `test.parquet`。这些是脚本的默认路径，脚本未固定这些文件的上游修订号。[启动脚本](Rethinking-OPD-main/on_policy_distillation.sh)
