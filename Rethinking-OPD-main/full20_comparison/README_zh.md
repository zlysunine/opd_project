# SFT、GRPO 与已完成的 OPSD 全参数 20 步实验

每种方法从同一份 Qwen3-1.7B-Base 初始化。三组共享训练题序、学生提示模板、冻结探针和评分协议。两组新训练的实验目录分别为 `run/sft`、`run/grpo`。对照组取自 `../opsd_full20/run`。

| 配置 | SFT | GRPO |
| --- | --- | --- |
| 每次更新 | 8 道不同题，每题 1 条参考解 | 相同 8 题，每题由更新前的学生独立采样 8 条回答 |
| 监督 | DeepMath 的 `r1_solution_1` 和终止符，交叉熵只覆盖回答 | 回答最终答案正确得 1，否则得 0，按题组用样本标准差归一 |
| 训练输入 | 学生参考解字段为空 | 相同的空字段学生提示 |
| 采样与损失 | 参考解每题使用一次 | 温度 1、top_p 1。PPO clip 0.2、dual-clip 3，每批一次更新，无额外 KL 或熵奖励 |
| 总量 | 20 步，160 题，160 条参考解 | 20 步，160 题，1,280 条当轮策略回答 |

两组均使用 8 张 RTX 4090、全参数 FSDP、BF16 计算、FP32 主权重及 AdamW 状态、梯度重计算。学习率恒定为 1e−6，betas 为 (0.9, 0.999)，eps 为 1e−8，weight decay 为 0.01，梯度裁剪为 1.0。随机种子为 42。每批损失按全局有效回答 token 数归一。模型和数据修订号、实际题序 SHA-256 见各组的 `config.json`。GRPO 在生成回答后用同一检查点计算所选 token 的 log-prob，旧策略分支停止梯度。每批只有一次更新且 dropout 为零，更新前的概率比为 1。

## 输出与复查

- `run/{sft,grpo}/step_XX/complete.json` 保存每步实际 token 数、前后权重 SHA-256、训练模式、梯度范数及显存测量。对应的 `training_examples.jsonl` 保存实际监督 token 和题目 ID。
- `run/{sft,grpo}/generation` 保存逐次回答。共同 Base 有 50 道 DeepMath 和 30 道 AIME24，每题采样 12 次。复用前按权重、采样设置、种子及实际 prompt IDs 逐条核对。两种方法均在第 5、10、20 步重新采样。相同的 54 道表征探针在第 0、1、5、10、20 步检查。
- `run/all_scores.csv` 包含三种方法的逐次评分，三组第 0 步为同一份数据。`run/scientific_audit.json` 保存逐项验收和按题配对 bootstrap 区间。`OPSD_SFT_GRPO_full20_results.html` 是可独立离线打开的三组对照报告。`run/verification.json` 在报告成功生成后写入。
- `run/sft_preflight_before_recompute` 为正式训练前的试跑。正式 SFT 从 Base 独立启动，逐步核验训练模式，汇总时只读取 `run/sft`。
- 查看运行状态可执行 `systemctl --user status full20-comparison.service`。训练日志在 `run/sft.log`、`run/grpo/update_XX.log`，阶段日志在 `run/experiment.log`。服务独立于发起命令的终端，断电或系统重启后需要另行恢复。
- 在仓库根目录以实验环境运行 `python -m full20_comparison.run` 可按收据恢复。入口使用独占锁并复用已验证的生成文件。目标函数回归测试使用 `python -m unittest full20_comparison.test_objective`。
