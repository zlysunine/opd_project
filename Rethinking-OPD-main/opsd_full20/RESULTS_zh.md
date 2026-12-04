# 全参数 OPSD 20 步实验结果

| Step | 评测集 | 答对 / 采样数 | mean@12 |
|---:|---|---:|---:|
| 0 | aime24 | 12/360 | 3.33% |
| 0 | heldout_probe | 240/600 | 40.00% |
| 5 | aime24 | 10/360 | 2.78% |
| 5 | heldout_probe | 244/600 | 40.67% |
| 10 | aime24 | 18/360 | 5.00% |
| 10 | heldout_probe | 241/600 | 40.17% |
| 20 | aime24 | 9/360 | 2.50% |
| 20 | heldout_probe | 114/600 | 19.00% |

AIME24 从 Base 到 Step 20 变化 -0.83 个百分点，按题配对 bootstrap 95% 区间 [-3.61, +1.39]。

DeepMath monitor50 从 Base 到 Step 20 变化 -21.00 个百分点，按题配对 bootstrap 95% 区间 [-27.67, -14.50]。

单 seed。历史 LoRA 的留出结果使用旧提示和 greedy 评测，本轮使用共享参考槽及独立采样；两次训练的题目顺序、有效 token 数与预算也需分别核对。

## 训练与表征

共有 1,720,574,976 个独立参数参与训练。20 次 AdamW 更新覆盖 160 道不同题和 1,280 条自主回答，有效监督 1,219,809 tokens。

| Step | Heldout 上最后一层 prompt_last 的平均 cosine distance | 平均 relative L2 | 平均 hidden NRMSE | 有效题数 |
|---:|---:|---:|---:|---:|
| 0 | 9.10383e-16 | 0 | 0 | 50 |
| 1 | 7.49305e-05 | 0.0125562 | 0.0618401 | 50 |
| 5 | 0.000631283 | 0.0396611 | 0.195097 | 50 |
| 10 | 0.00775169 | 0.144813 | 0.711861 | 50 |
| 20 | 0.0643879 | 0.519463 | 2.5554 | 50 |

全部 anchor、层、样本数和题目均值区间见 [表征汇总](run/hidden/summary_all_steps.csv)，每题、每层的基线尺度及原始 RMSE 见 [表征明细](run/hidden/all_steps.csv)。[行为与几何交互报告](run/OPSD_report.html) · [验收记录](run/verification.json)

按层和 anchor 查看三种位移曲线：[Step 0](run/hidden/layer_anchor_00.png) · [Step 1](run/hidden/layer_anchor_01.png) · [Step 5](run/hidden/layer_anchor_05.png) · [Step 10](run/hidden/layer_anchor_10.png) · [Step 20](run/hidden/layer_anchor_20.png)

## 计算预算与可比性

训练 rollout 与更新阶段的计时合计 69.4 分钟，含每轮模型导出。每条回答平均 953.0 tokens，教师前向共 3,399,225 tokens。
FSDP allocator 单卡最大保留显存 17,692 MiB，全程每 5 秒轮询的单卡设备显存观测最大值 20,841 MiB。后者包含引擎和 CUDA 上下文。
第 5 步后据第 3–5 步中位数估计剩余训练 33.9 分钟。AIME24 单卡 12 次试采样含启动 149.3 tokens/s，长度 P50=523、P90=953.1。按这道题和八卡线性扩展粗估 3,840 次约 34.7 分钟；Step 0/5/10 的 mean@12 阶段共计 21.7 分钟，另有测速 52.0 秒。Step 20 的收据仅记录恢复后的收尾耗时，四个阶段的完整合计未记录。
历史 LoRA 和本轮各做 20 次更新、1,280 条回答。历史累计优化 920,377 tokens（平均 719.0），本轮 1,219,809。历史归档未提供逐步的训练题目 ID，本轮 20×8 题序已持久化，不能确认两次题序一致。历史 teacher-forward 预算 9,504,891 包含原实现计量，本轮按每次实际前向的有效 prompt+response 数计。
AIME24 共 30 题；相对 2,814 道训练候选的字符 3–5 gram 最大余弦相似度为 0.3484，阈值 0.80 下疑似重复为 0。完整 512 题 validation 保留在冻结划分中，本轮主能力评估使用另划出的 50 题 monitor 和 AIME24。
第 5 步首次测速时诊断进程仍占用显存，vLLM 显存预检失败。释放诊断进程后测速成功，续跑从已提交 checkpoint 恢复，optimizer 更新次数单独核对。保留 [首次诊断日志](run/drift_05.log) 与 [成功测速记录](run/aime24_speed_sample.json)。
本轮评测最长生成 16,384 tokens。单次训练、每题 12 次采样的小基准主要用于描述这次轨迹，AIME24 的绝对分数不构成对较长生成协议的复现。

[每次回答的评分索引](run/evaluation/all_samples.csv) · [未答对样本及截断/抽取标记](run/evaluation/incorrect_samples.csv) · [训练题序](run/schedule.json) · [实际 token ID 核验](run/prompt_identity.json) · [原始训练及重判核验](run/independent_audit.json) · [逐步训练收据](run/training_metrics.jsonl) · [逐步回答长度与截断](run/train/rollout_lengths.csv) · [环境与拓扑](run/hardware.json) · [复现入口与配置](README_zh.md)
