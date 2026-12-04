import json
from .common import HERE,RUN,CFG,ROOT,rows,write,write_rows
from scripts.research.common import file_hash

def save_budgets(history):
    cumulative={'rollout_tokens':0,'optimized_tokens':0,'teacher_forward_tokens':0,'wall_seconds':0.}
    normalized=[]
    for h in history:
        cumulative['rollout_tokens']+=h['optimized_tokens']
        cumulative['optimized_tokens']+=h['optimized_tokens']
        cumulative['teacher_forward_tokens']+=h['teacher_forward_tokens']
        generation=json.loads((RUN/'generation'/f"{h['step']-1:02d}_train"/'complete.json').read_text())
        cumulative['wall_seconds']+=generation['wall_seconds']+h['update_process_seconds']
        normalized.append(dict(step=h['step'],budget=dict(cumulative),metrics={**h['metrics'],'actor/forward_kl':h['forward_kl'],'actor/grad_norm':h['grad_norm']}))
    write_rows(RUN/'train/metrics.jsonl',normalized)
    return cumulative

def report():
    history=[]
    for step in range(1,21):
        item=json.loads((RUN/f'step_{step:02d}'/'complete.json').read_text())
        assert item['step']==item['optimizer_updates']==step and item['rollouts']==64
        assert item['trainable_parameters']==item['total_parameters'] and item['changed_fp32_elements']>0
        assert item['source_sha256']==(history[-1]['policy_sha256'] if history else file_hash(RUN.parent/'inputs/base/model.safetensors'))
        history.append(item)
    write_rows(RUN/'training_metrics.jsonl',history)
    stats=[json.loads((RUN/'evaluation'/f'{s:02d}_{k}.json').read_text())|dict(step=s,split=k)
           for s in CFG['eval_steps'] for k in ('aime24','heldout_probe')]
    assert sum(v['samples'] for v in stats)==3840
    assert len({p for v in history for p in v['unique_question_ids']})==160
    for s in CFG['monitor_steps']:
        assert (RUN/'hidden'/f'step_{s:02d}.csv').is_file() and (RUN/'analysis/steps'/f'step_{s:06d}'/'complete.json').is_file()
    cumulative = save_budgets(history)
    from analysis.report import report as render_historical_figures
    legacy_report = render_historical_figures(RUN)
    entry = RUN/'OPSD_report.html'
    if not entry.exists():
        entry.symlink_to((legacy_report/'OPSD_report.html').relative_to(RUN))
    import pandas as pd
    detail=[r for step in CFG['monitor_steps'] for r in rows(RUN/'hidden'/f'step_{step:02d}.jsonl')]
    write_rows(RUN/'hidden/all_steps.jsonl',detail)
    pd.DataFrame(detail).to_csv(RUN/'hidden/all_steps.csv',index=False)
    summaries=pd.concat([pd.read_csv(RUN/'hidden'/f'summary_{s:02d}.csv') for s in CFG['monitor_steps']],ignore_index=True)
    summaries.to_csv(RUN/'hidden/summary_all_steps.csv',index=False)

    verification = dict(optimizer_steps=20,rollouts=1280,exposed_questions=160,optimized_tokens=sum(v['optimized_tokens'] for v in history),
          teacher_forward_tokens=sum(v['teacher_forward_tokens'] for v in history),trainable_parameters=history[-1]['trainable_parameters'],
          eval_samples=3840,mean_at_12=stats,monitor_steps=CFG['monitor_steps'])
    lines=['# 全参数 OPSD 20 步实验结果','','| Step | 评测集 | 答对 / 采样数 | mean@12 |','|---:|---|---:|---:|']
    lines.extend(f"| {r['step']} | {r['split']} | {r['correct']}/{r['samples']} | {r['mean_at_12']:.2%} |" for r in stats)
    import numpy as np
    paired_results=[]
    for split in ('aime24','heldout_probe'):
        base=next(r for r in stats if r['step']==0 and r['split']==split)
        end=next(r for r in stats if r['step']==20 and r['split']==split)
        before,after=base['correct_out_of_12_by_question'],end['correct_out_of_12_by_question']
        assert set(before)==set(after)
        change=np.array([(after[q]-before[q])/12 for q in sorted(before)])
        rng=np.random.default_rng(42)
        boot=change[rng.integers(len(change),size=(10000,len(change)))].mean(axis=1)
        lo,hi=np.quantile(boot,[.025,.975])
        name='AIME24' if split=='aime24' else 'DeepMath monitor50'
        paired_results.append(dict(split=split,delta=float(change.mean()),paired_ci95=[float(lo),float(hi)],questions=len(change)))
        lines.append('')
        lines.append(f"{name} 从 Base 到 Step 20 变化 {change.mean()*100:+.2f} 个百分点，按题配对 bootstrap 95% 区间 [{lo*100:+.2f}, {hi*100:+.2f}]。")
    write(RUN/'evaluation/paired_change.json',dict(seed=42,replicates=10000,unit='question',comparisons=paired_results))
    lines += ['','单 seed。历史 LoRA 的留出结果使用旧提示和 greedy 评测，本轮使用共享参考槽及独立采样；两次训练的题目顺序、有效 token 数与预算也需分别核对。']
    token_total=sum(h['optimized_tokens'] for h in history)
    lines += ['', '## 训练与表征', '',
              f"共有 {history[-1]['total_parameters']:,} 个独立参数参与训练。20 次 AdamW 更新覆盖 160 道不同题和 1,280 条自主回答，有效监督 {token_total:,} tokens。",
              '', '| Step | Heldout 上最后一层 prompt_last 的平均 cosine distance | 平均 relative L2 | 平均 hidden NRMSE | 有效题数 |',
              '|---:|---:|---:|---:|---:|']
    for st in CFG['monitor_steps']:
        subset=summaries[(summaries.step==st)&(summaries.layer==28)&(summaries.anchor=='prompt_last')&(summaries.split=='heldout_probe')].set_index('metric')
        measures=[subset.loc[k,'mean'] for k in ('hidden_cosine_distance_to_base','hidden_relative_l2_to_base','hidden_nrmse_to_base')]
        lines.append(f"| {st} | {measures[0]:.6g} | {measures[1]:.6g} | {measures[2]:.6g} | {int(subset.loc['hidden_relative_l2_to_base','count'])} |")
    lines += ['', '全部 anchor、层、样本数和题目均值区间见 [表征汇总](hidden/summary_all_steps.csv)，每题、每层的基线尺度及原始 RMSE 见 [表征明细](hidden/all_steps.csv)。[行为与几何交互报告](OPSD_report.html) · [验收记录](verification.json)']
    lines += ['', '按层和 anchor 查看三种位移曲线：'+' · '.join(f'[Step {step}](hidden/layer_anchor_{step:02d}.png)' for step in CFG['monitor_steps'])]
    from .audit import audit
    audit()
    lines.extend(performance_notes(history, cumulative))
    markdown='\n'.join(lines)+'\n'
    (RUN/'RESULTS_zh.md').write_text(markdown)
    import re
    # The versioned summary lives beside the config. Keep its links valid
    # when opened from the experiment directory instead of the raw run.
    def parent_link(match):
        target=match.group(1)
        return ']('+ (target[3:] if target.startswith('../') else 'run/'+target) +')'
    (HERE/'RESULTS_zh.md').write_text(re.sub(r'\]\(([^)]+)\)',parent_link,markdown))

    verification['paired_step20_vs_base']=paired_results
    write(RUN/'verification.json',verification)


def performance_notes(history, cumulative):
    import csv
    pilot=json.loads((RUN/'aime24_speed_sample.json').read_text())
    estimate=json.loads((RUN/'estimate_after_step5.json').read_text())
    count=sum(h['rollouts'] for h in history)
    total=cumulative['optimized_tokens']
    old=rows(ROOT/'results/20261028_qwen17b_opsd20/data/training_metrics.jsonl')[-1]['budget']
    eval_seconds=[json.loads((RUN/'generation'/f'{step:02d}_mean12/complete.json').read_text())['wall_seconds'] for step in CFG['eval_steps'] if step<20]
    peak_reserved=max(rank['peak_reserved_mib'] for h in history for rank in h['rank_measurements'])
    with (RUN/'gpu_telemetry.csv').open() as stream:
        peak_device=max(int(r['used_mib']) for r in csv.DictReader(stream) if r.get('used_mib'))
    mean_pilot_tokens=pilot['wall_seconds_including_startup']*pilot['actual_tokens_per_second']/pilot['requests']
    estimated_eval=3840*mean_pilot_tokens/(8*pilot['actual_tokens_per_second'])
    return [
        '', '## 计算预算与可比性', '',
        f"训练 rollout 与更新阶段的计时合计 {cumulative['wall_seconds']/60:.1f} 分钟，含每轮模型导出。每条回答平均 {total/count:.1f} tokens，教师前向共 {cumulative['teacher_forward_tokens']:,} tokens。",
        f"FSDP allocator 单卡最大保留显存 {peak_reserved:,.0f} MiB，全程每 5 秒轮询的单卡设备显存观测最大值 {peak_device:,} MiB。后者包含引擎和 CUDA 上下文。",
        f"第 5 步后据第 3–5 步中位数估计剩余训练 {estimate['remaining_training_seconds']/60:.1f} 分钟。AIME24 单卡 12 次试采样含启动 {pilot['actual_tokens_per_second']:.1f} tokens/s，长度 P50={pilot['p50']:.0f}、P90={pilot['p90']:.1f}。按这道题和八卡线性扩展粗估 3,840 次约 {estimated_eval/60:.1f} 分钟；Step 0/5/10 的 mean@12 阶段共计 {sum(eval_seconds)/60:.1f} 分钟，另有测速 {pilot['wall_seconds_including_startup']:.1f} 秒。Step 20 的收据仅记录恢复后的收尾耗时，四个阶段的完整合计未记录。",
        f"历史 LoRA 和本轮各做 20 次更新、1,280 条回答。历史累计优化 {int(old['optimized_tokens']):,} tokens（平均 {old['optimized_tokens']/1280:.1f}），本轮 {total:,}。历史归档未提供逐步的训练题目 ID，本轮 20×8 题序已持久化，不能确认两次题序一致。历史 teacher-forward 预算 {int(old['teacher_forward_tokens']):,} 包含原实现计量，本轮按每次实际前向的有效 prompt+response 数计。",
        'AIME24 共 30 题；相对 2,814 道训练候选的字符 3–5 gram 最大余弦相似度为 0.3484，阈值 0.80 下疑似重复为 0。完整 512 题 validation 保留在冻结划分中，本轮主能力评估使用另划出的 50 题 monitor 和 AIME24。',
        '第 5 步首次测速时诊断进程仍占用显存，vLLM 显存预检失败。释放诊断进程后测速成功，续跑从已提交 checkpoint 恢复，optimizer 更新次数单独核对。保留 [首次诊断日志](drift_05.log) 与 [成功测速记录](aime24_speed_sample.json)。',
        '本轮评测最长生成 16,384 tokens。单次训练、每题 12 次采样的小基准主要用于描述这次轨迹，AIME24 的绝对分数不构成对较长生成协议的复现。',
        '', '[每次回答的评分索引](evaluation/all_samples.csv) · [未答对样本及截断/抽取标记](evaluation/incorrect_samples.csv) · [训练题序](schedule.json) · [实际 token ID 核验](prompt_identity.json) · [原始训练及重判核验](independent_audit.json) · [逐步训练收据](training_metrics.jsonl) · [逐步回答长度与截断](train/rollout_lengths.csv) · [环境与拓扑](hardware.json) · [复现入口与配置](../README_zh.md)'
    ]
