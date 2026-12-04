# OPSD / SFT / GRPO：20步训练的分布、表征与解题结果

整理日期：2026-11-10（Asia/Shanghai）。OPSD来自2026-10-28历史实验，SFT/GRPO来自2026-11-10。按在线训练→固定前缀→表征→曲率→自主生成→证据范围组织。

**OPSD自身基线50%→46%；SFT自身基线48%→50%；GRPO自身基线48%→52%。三者相对各自基线的准确率变化区间均含0。SFT/GRPO严格共享训练题顺序；历史OPSD缺少逐步ID收据且生成后端不同，不能作严格三方法因果排名。**

## 1. 配置与可比范围

三份运行均为Qwen3-1.7B-Base、DeepMath难度5–7、reference=r1_solution_1；LoRA r16/alpha32/all-linear、学习率1e-6、seed42，20步×8题×8序列。训练池2814、validation512、heldout50、train_probe4。训练/live回答上限16384，prompt上限2048；固定回答和几何窗口256，anchors为prompt_last/response32/response128。监测0/1/5/10/20。

OPSD以当前actor加固定reference提供停止梯度的特权logits，直接最小化全词表KL(T_s‖S_s)，teacher随actor逐batch变化。SFT每题reference实际重复8份，训练response-only CE。GRPO每题采样8条，用0/1答案reward、组内标准化优势，无KL/熵/格式奖励。本报告对SFT/GRPO只分析无特权当前模型相对初始Base的变化。三种loss定义不同，不用loss数值横向判断优劣。

本轮SFT/GRPO的160道不同训练题及逐步顺序完全相同；历史OPSD只确认160次题目暴露，缺少逐步题目ID收据，不能声称题序完全相同。SFT同一reference的重复也不等于8份独立采样监督。

历史OPSD自主生成使用HF eager，本轮SFT/GRPO使用vLLM；相同Base的自主生成正确率为25/50与24/50。因此三条能力曲线必须各自以本运行step0为基准。固定诊断仍用HF eager、相同冻结回答，已核对三者step0诊断标量完全一致；这使固定输入的描述性对照更有依据，但不能消除训练过程差异。heldout参与过工程验收，未用于梯度训练，不是完全未触碰的外部测试集。

## 2. 在线训练：OPSD完整指标与两个对照目标

| 方法/指标 | 前5步均值 | 后5步均值 |
|---|---:|---:|
| OPSD · actor/forward_kl | 0.01879011 | 0.01961649 |
| OPSD · opd/overlap_ratio | 0.9343667 | 0.9364359 |
| OPSD · opd/overlap_token_advantage | -0.001142977 | -0.00116273 |
| OPSD · opd/student_entropy | 1.55969 | 1.442881 |
| OPSD · opd/teacher_entropy | 1.564852 | 1.448757 |
| OPSD · opd/entropy_gap | 0.06741715 | 0.06778695 |
| SFT · sft/response_ce | 0.7398209 | 0.7296817 |
| SFT · actor/grad_norm | 0.4007347 | 0.4053895 |
| GRPO · actor/pg_loss | 0.09867876 | 0.1080348 |
| GRPO · actor/entropy | 1.329184 | 1.806438 |
| GRPO · grpo/reward_mean | 0.1375 | 0.15625 |
| GRPO · grpo/zero_variance_group_fraction | 0.375 | 0.45 |

OPSD在线前向KL就是直接优化的目标；overlap、OTA、学生/教师熵及熵差在学生实际rollout的全部有效位置上统计。不同步的题目、回答与自教师参数都变，首尾值不是固定集上的收敛检验。OTA为top-k交集内重归一化负KL/交集大小，不是GRPO优势。

GRPO整轮平均41.875%的题目组reward方差为0，本组没有相对优势信号。SFT/GRPO没有在线特权logits训练教师，不为它们编造在线OPSD overlap/OTA；它们在下节比较当前模型和初始Base的分布变化。

## 3. 固定前缀：三方法当前模型相对初始Base的变化

| 指标 | 共同固定诊断step0 | OPSD step20 | SFT step20 | GRPO step20 |
|---|---:|---:|---:|---:|
| kl_to_initial_nats | 0 | 0.001387096 | 0.001421464 | 0.001405059 |
| token_top16_overlap_to_initial | 1 | 0.9824017 | 0.9824487 | 0.9824487 |
| overlap_token_advantage_to_initial_nats | 0 | -8.642068e-05 | -8.871916e-05 | -8.780627e-05 |
| student_entropy_nats | 0.794092 | 0.7943716 | 0.7956843 | 0.7931048 |
| initial_student_entropy_nats | 0.794092 | 0.794092 | 0.794092 | 0.794092 |
| entropy_gap_to_initial_abs_nats | 0 | 0.01854048 | 0.0186808 | 0.01837971 |

这里所有方法均比较M_s与各自未训练的M_0：KL、top-16 overlap、OTA、熵及其变化。输入题目和固定回答前缀跨checkpoint相同；指标描述参数变化对应的分布漂移，不直接判断好坏。全部有效token、全词表统计，与仅选1/32/128位置不同。OPSD额外保留真实学生/自教师的条件对齐诊断，SFT/GRPO不展示特权条件指标。

live池跨checkpoint使用不同自主回答，分布差异混合参数效应与访问状态效应。当前学生/初始学生也在同一条当前回答上评分，但跨步文本不固定。

## 4. 表征：当前模型与初始Base；OPSD另看师生对齐

| 方法/指标 | step20跨层和anchor范围 | 相对step0增加/减少 |
|---|---:|---:|
| OPSD · rsa_rho_to_initial | 0.9851186–0.9999953 | 0/84 |
| OPSD · linear_cka_to_initial | 0.9889606–0.9999997 | 0/84 |
| OPSD · rsa_rho_student_teacher | 0.271305–0.999663 | 51/33 |
| OPSD · linear_cka_student_teacher | 0.3305457–0.9997822 | 47/37 |
| OPSD · neighbor_overlap_k16 | 0.91625–1 | 0/82 |
| OPSD · rsa_rmse_to_initial | 3.451049e-05–0.01235452 | 84/0 |
| SFT · rsa_rho_to_initial | 0.9848709–0.9999964 | 0/84 |
| SFT · linear_cka_to_initial | 0.98987–0.9999997 | 0/84 |
| SFT · neighbor_overlap_k16 | 0.925–1 | 0/83 |
| SFT · rsa_rmse_to_initial | 1.04309e-05–0.003408131 | 84/0 |
| GRPO · rsa_rho_to_initial | 0.9826577–0.9999956 | 0/84 |
| GRPO · linear_cka_to_initial | 0.9882239–0.9999998 | 0/84 |
| GRPO · neighbor_overlap_k16 | 0.91–1 | 0/82 |
| GRPO · rsa_rmse_to_initial | 7.535902e-06–0.003231131 | 84/0 |

三方法以当前无特权模型M_s和初始Base M_0为共同主比较，分别记录RSA、Linear CKA、k16近邻重叠及RSM RMSE。SFT/GRPO各层与初始模型的关系结构仍高度接近，局部层和anchor出现小幅漂移。变化大小不能直接解释为性能改善或退化。仅OPSD另记录学生/当前自教师直接RSA，为51升/33降；不将这项解释扩展到SFT/GRPO。

RSA对同一题集构造余弦RSM，取上三角后做Spearman相关；不是逐题跨模型hidden向量余弦取平均。Linear CKA、k16近邻重叠也描述题间关系；RSM RMSE越大表示数值差异越大。response32/128取读入相应固定回答token后的block输出，没有达到位置的题不补向量。train_probe仅4题，k16没有定义，且不保证被实际训练抽中。

## 5. 曲率：原有层间形状与训练变化

| 方法 | step0/20最低曲率层 | C20−C0逐层范围（度） |
|---|---:|---:|
| OPSD | 16/16 | -0.005822434–0.002731194 |
| SFT | 16/16 | -0.008406157–0.001158697 |
| GRPO | 16/16 | -0.00947291–0.0007030065 |

三者最低平均曲率层均在训练前后保持为第16层。先前已存在的层间形状不能归为OPSD新增效果。曲率是连续hidden位移的转角（度），不是loss Hessian。图中展示同题固定回答的平均训练差值，不将live文本变化当参数效应。

## 6. 自主生成：各自基线与配对不确定性

| step | OPSD正确/N（历史eager） | SFT正确/N（vLLM） | GRPO正确/N（vLLM） |
|---|---:|---:|---:|
| 0 | 25/50 | 24/50 | 24/50 |
| 1 | 24/50 | 25/50 | 24/50 |
| 5 | 23/50 | 24/50 | 23/50 |
| 10 | 23/50 | 24/50 | 26/50 |
| 20 | 23/50 | 25/50 | 26/50 |

| 方法 | 最终抽取失败率 | 最终截断率 | 错→对 / 对→错 | 净变化及95%配对区间（百分点） | McNemar p |
|---|---:|---:|---:|---:|---:|
| OPSD | 14% | 2% | 4/6 | -4 [-16,+8] | 0.753906 |
| SFT | 22% | 4% | 3/2 | +2 [-6,+10] | 1 |
| GRPO | 10% | 2% | 3/1 | +4 [-4,+12] | 0.625 |

三种相对各自Base的变化区间均含0。OPSD下降2题，不足以断言OPSD损害能力；SFT/GRPO的小幅上升也不足以证明稳定提升。GRPO−SFT配对差为+2个百分点，区间[−4,+8]，p=1；只对这两组给出方法间配对检验。

OPSD配对区间根据历史逐题记录重新计算，2000次问题bootstrap、seed20261028；SFT/GRPO沿用服务器已归档区间，2000次、seed42，本地缺少它们的逐题原始正误ID，未独立重算。不同seed不是置信区间无法比较的根本原因，关键是不同执行过程不能被伪装成同一实验。

OPSD最终抽取失败14%，SFT22%，GRPO10%。失败/截断仍留在主正确率分母，二者可能重叠，不能相加。需服务器原始回答才能解释语义与格式失败原因；特权教师自主生成正确率未单独测量，不把诊断logits指标当教师正确率。

## 7. 数值解释与证据范围

SFT/GRPO零更新active LoRA与同路径Base在审计位置完全一致，但BF16合并导出后存在非零KL。这些抽样状态和全题分布的方向、权重不同，不能直接相减校正。它们说明导出路径误差不可忽略；不能把全部小幅分布/表征差异都解释为训练机制。此审计没有证明历史OPSD或vLLM与HF逐位一致。

本轮验证两个归档SHA清单，并交叉核对82,980条SFT/GRPO checkpoint标量、40行训练及20步两组题目收据。另验证历史OPSD的59个源文件、41,490条checkpoint标量、20行训练，并复算历史分布、曲率和行为聚合。固定诊断step0跨三方法一致。

本地没有模型、完整checkpoint及逐题hidden数组。SFT/GRPO没有新增RSA/CKA或曲率配对置信区间。需要统一后端的零更新几何对照、更多独立题目与seed；如需严格三组因果比较，应重跑OPSD并保留逐步ID。

复现：`python -m scripts.research.build_sft_grpo_reading`。只读归档，不启动训练。
