# 8×RTX 4090 上的全参数 OPSD

[单文件离线 HTML 实验结果](OPSD_full20_results.html)参考 SFT/GRPO 实验解读的阅读顺序，包含在线训练、固定前缀分布、表征、曲率、能力评测与完整交互诊断。可在仓库根目录用 `python -m opsd_full20.summary_html` 从已验收结果重建。

本目录独立于原有三组训练入口。历史实验设计来自 [OPSD 实际训练配置](../results/20261028_qwen17b_opsd20/provenance/opsd/training_config.json) 和 [最终 Hydra 配置](../results/20261028_qwen17b_opsd20/provenance/opsd/train/verl_resolved_config.json)。精确 revision 与新协议见 [config.json](config.json)。

| 历史运行键 | 新实现 |
|---|---|
| training_mode=lora, lora_rank=16 | training_mode=full。FSDP 按 decoder block 分片，对共享 embedding / LM head 去重计数并检查全部参数可训练。 |
| actor.optim, fsdp_config.model_dtype | AdamW，FP32 参数与优化器状态，BF16 计算。沿用 lr=1e-6、betas、权重衰减、全局梯度裁剪及恒定学习率。历史 torch.optim.AdamW 无 eps 覆盖，使用其默认值 1e-8。 |
| train_batch_size=8, rollout.n=8, ppo_micro_batch_size_per_gpu=1 | seed 42 固定 160 个不重复训练 ID。每个训练步 64 条学生回答，八个 rank 各八个 microbatch。只在全批结束时更新一次。 |
| opsd.loss_type, teacher_update_policy | 复用仓库的全词表 KL(q‖p)。师生共用更新前参数与学生回答，teacher no_grad；长度不同的序列按全局有效回答 token 总数归一，首个 EOS 计入。 |
| plain_completion | 数学指令沿用 answer_protocol。按用户指定的新约束，师生共享 Reference information 字段，学生填空串，教师填 DeepMath 的 r1_solution_1。冻结成员按历史 ID 恢复；新 Base 回答和表示在新提示下单独冻结。 |
| 单卡 FSDP + vLLM | 八卡原生 PyTorch FSDP + vLLM 分阶段执行。每轮 vLLM 从该步导出的 BF16 全量权重启动，进程退出后再启动训练。每个生成收据关联模型 SHA256。以 rank 分片保存完整 FP32 参数和优化器供下一步恢复。 |
| monitor.optimizer_steps | 0/1/5/10/20 保留 greedy 行为、全 token 分布、教师/学生几何及 RSA/CKA 等历史诊断。冻结 Base 的同一批 54 题和回答前 256 tokens，用同题同层同位置比较三个新距离。缺失 anchor 留空；零范数使方向未定义。 |
| greedy 正确率 | 主能力评测改为 0/5/10/20 的 DeepMath50 和 AIME24 mean@12。每次独立采样温度 0.7、top_p 0.95、上限 16,384 tokens。保存 seed、文本、token IDs、提取和判分；跨 checkpoint 对齐采样 seed。旧 greedy 仅用于历史诊断。 |

## 执行与恢复

在项目根目录运行 `bash opsd_full20/run.sh`。需要 GPU 训练环境的 PyTorch、Transformers、PyArrow、SciPy、scikit-learn、pandas、matplotlib、pylatexenc；vLLM 使用独立 Python，可通过 `OPSD_VLLM_PYTHON` 指定。正式运行的版本和硬件记录在 `run/`。大模型、数据与 checkpoint 写在数据盘本目录。公开输入按固定 revision 获取并按官方 Git blob / LFS 哈希核验。

准备阶段将原生 DeepMath 的规范化题目 ID 与归档成员表逐题连接，核验难度、参考解答案、教师上下文、划分隔离，保存原始行号。AIME24 通过字符 n-gram 相似度与训练池比对。训练不使用 AIME24 或监测集的分数。训练采用先完成第 1 步并审计导出，再从完整状态恢复到第 3、5 步审计，随后完成 20 步的顺序。收集的全部 checkpoint 用于离线评测。

- `run/data_identity.json`、`run/data/`、`run/schedule.json`、`run/leakage.json` 保存数据成员、来源及题目顺序。
- `run/generation/` 保存每条生成和引擎日志，`run/step_XX/` 保存优化器、模型和训练收据。
- `run/evaluation/` 保存独立采样评测，`run/analysis/` 保存历史诊断，`run/hidden/` 保存三种距离的逐题 JSONL、CSV、标准差、有效题数和逐层图。
- `run/verification.json` 与 `run/RESULTS_zh.md` 仅在训练和评测均通过验收后生成。历史 LoRA 的 greedy 正确率与本次 mean@12 使用不同估计量。

## 仓库与历史三组实验

| 目录或入口 | 与本实验相关的职责 |
|---|---|
| `run_base_comparison.sh`、`run_controlled_comparison.sh`、`scripts/research/` | 历史三组的编排、数据准备、数学答案规范、模型适配、训练与结果导出 |
| `configs/`、`configs/research/` | 研究设计模板及服务器执行配置。实际运行值保存在各结果的 provenance 或分组 training_config 中 |
| `verl/verl/workers/actor/`、`verl/verl/utils/` | 历史 actor 更新、特权提示、response 对齐、全词表 KL 及 Top-k 诊断 |
| `analysis/`、`tests/research/` | 冻结题目与回答、抓取 decoder block 输出、分布/几何/行为统计、交互报告与回归 |
| `results/20261028_qwen17b_opsd20/`、`results/20261110_qwen17b_sft_grpo20/` | 历史正式实验的配置、收据、原始统计和报告 |
| `opsd_full20/` | 本轮独立配置、8 卡训练入口、评测、核验和结果 |

以下三组历史实验均独立初始化自同一 revision 的 Qwen3-1.7B-Base，使用同一 DeepMath 难度范围、训练候选 2,814 题、validation 512 题、监测题 50+4。三组均使用 LoRA（r=16，alpha=32，all-linear）与 AdamW（LR 1e-6，betas 0.9/0.999，eps 1e-8，weight decay 0.01，clip 1，恒定 LR，零 warmup）。训练共 20 次更新，每步 8 题、64 条序列。学生 prompt 上限 2,048，回答上限 16,384。

| 历史组别 | 每题的 8 条训练序列和目标 | 实际优化回答 tokens | 历史 heldout greedy，Base → Step 20 |
|---|---|---:|---:|
| OPSD LoRA | 学生自主采样 8 次；同一组参数加参考解产生教师分布，按有效回答 token 优化全词表 KL(teacher‖student) | 920,377 | 25/50 → 23/50 |
| SFT LoRA | 将同一条已验证参考解重复 8 次，按有效回答 token 优化 CE | 2,048,096 | 24/50 → 25/50 |
| GRPO LoRA | 学生自主采样 8 次，按答案 0/1 奖励计算组内标准化优势；无 KL、熵和格式奖励 | 938,398 | 24/50 → 26/50 |

SFT 与 GRPO 在同一张 A800 80GB 上分别完成，二者的 160 个实际训练 ID 及暴露顺序经过配对核验。旧 OPSD 与后二者的 Base 生成后端和基线实测值不同。历史原始来源见 [OPSD 交接](../results/20261028_qwen17b_opsd20/HANDOFF_zh.md)、[SFT/GRPO 交接](../results/20261110_qwen17b_sft_grpo20/HANDOFF_zh.md)、[SFT 配置](../results/20261110_qwen17b_sft_grpo20/sft/training_config.json) 和 [GRPO 配置](../results/20261110_qwen17b_sft_grpo20/grpo/training_config.json)。

## 本轮参考解与验证

`prepare.py` 从每个固定成员对应的原始 Parquet 行取 `r1_solution_1`，检查难度、题目、解答的最终答案与标准答案、两种条件的 token 长度，并按历史次序保留第一个合格的同题记录。标准答案用于校验和评测，教师读到的是整篇已验证参考解。新导出的每行保留 `native_row` 和 `privilege_text`。四份历史划分按旧序列化方式重建，逐文件 SHA256 全部与归档一致。[划分核验](run/historical_split_verification.json)

`common.prompt(question, reference='')` 构造完整 plain-completion 文本，两边的标题、换行、题干、数学指令、末尾回答位置相同。学生传空串，教师传参考解。全部启用原始 tokenizer、`add_special_tokens=False`。使用 3,406 个唯一题目（含 AIME24）检查空教师与学生逐 token ID 相等；3,376 个 DeepMath 唯一题目另外检查非空教师编码与学生不同。训练时另行断言重新编码的学生输入与 vLLM 返回的 prompt IDs 逐个一致。[共享模板](common.py) · [真实 tokenizer 核验](run/prompt_identity.json)

每个 rank 单序列、无 padding，按回答长度在 rank 间分摊。FP32 AdamW 状态按卡分片，CPU 用于 checkpoint 持久化与导出。切换至独立 PyTorch FSDP 入口的原因是仓库的历史受控入口对 LoRA 有方法验收条件；本轮直接复用仓库 KL、诊断及答案判分函数。训练时教师和学生读取同一个 FSDP 模块。旧教师模板带专属前缀，本轮在数学提示前统一增加可为空的参考槽，这也是与旧 LoRA 的协议差异。

[本轮统计结果](run/RESULTS_zh.md) · [运行源码补丁](run/source.diff) · [逐文件哈希](run/source_hashes.json) · [硬件与软件](run/hardware.json) · [训练环境](run/train-pip-freeze.txt) · [生成环境](run/rollout-pip-freeze.txt)

实际模板如下。末尾保留一个换行。

```text
Reference information:
{reference}

Problem:
{question}

Instructions:
Solve the problem carefully.
Finish your response with exactly one final-answer line:
Final answer: \boxed{YOUR_ANSWER}

Inside the box, write only the final answer, without explanation.
For true/false questions, write True or False.
For multiple-choice questions, write the option label given in the problem.
Do not write anything after the final-answer line.

Solution:
```

分布诊断按整条回答在 GPU 1–7 上分工，每个进程调用仓库原始 `trajectory_metrics` 对全部有效回答 token 计量。GPU 0 用相同 prompt 和回答重新计算一条真实轨迹，核对各指标的 token 计数与未归一化总和，再执行单一冻结池的几何提取、排序和聚合。逐分区输入、权重哈希、结果与跨卡复算收据保存在 `run/analysis/trajectory_scores/`。

本次长任务配有用户级 systemd 服务 `opsd-full20-guard`。服务等待原运行器的同一把实验锁，接管时先等待残留训练或分析进程结束，再使用已验证 checkpoint 及逐条采样继续。可用 `systemctl --user status opsd-full20-guard` 和 `tail -f opsd_full20/run/resume_guard.log` 查看。普通终端关闭不影响该服务。服务器的用户管理器为 `Linger=no`，全账户注销或服务器重启后可在项目根目录用 `bash opsd_full20/run.sh` 恢复。
