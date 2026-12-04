"""Extend the archived offline explorer with the full-FT evaluation and hidden distances."""
import base64
import csv
import json
import statistics
from string import Template
from collections import defaultdict
from html import escape

from .common import HERE, RUN
from scripts.research.build_metric_report import default_variant, metric_entry, scalar_point
from scripts.research.common import file_hash


SPLITS = {'aime24': 'AIME24', 'heldout_probe': 'DeepMath monitor50', 'train_probe': '训练探针'}
DISTANCES = {
    'hidden_cosine_distance_to_base': ('隐藏状态余弦距离', '1 − cosine', '比较当前向量与 Base 向量的方向。'),
    'hidden_relative_l2_to_base': ('隐藏状态相对 L2 距离', '相对 L2', '差向量的 L2 范数除以该题 Base 向量的 L2 范数。'),
    'hidden_nrmse_to_base': ('隐藏状态归一化 RMSE', '隐藏状态 NRMSE', '逐题 RMSE 除以同层、同位置在整个冻结 Base 池的固定尺度。'),
}


def read(path):
    return json.loads(path.read_text())


def bundled_csv(label, path):
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<a class="btn" download="{escape(path.name)}" href="data:text/csv;base64,{encoded}">{label}</a>'


def entry(name, title, unit, note, variants):
    result = metric_entry(name, 'analysis', variants)
    result.update(title=title, unit=unit, category='全参数 OPSD', notes=[note], png=None)
    return default_variant(result)


def table(headers, data):
    header = ''.join(f'<th>{escape(h)}</th>' for h in headers)
    body = ''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in data)
    return f'<div class="tablebox"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def chart_series(payload, stats):
    training = [json.loads(line) for line in (RUN/'training_metrics.jsonl').read_text().splitlines()]
    by_name = {
        'kl_to_initial_nats', 'token_top16_overlap_to_initial', 'overlap_token_advantage_to_initial_nats',
        'kl_student_teacher_nats', 'kl_teacher_student_nats', 'token_top16_overlap',
        'overlap_token_advantage_nats', 'student_entropy_nats', 'teacher_entropy_nats',
        'initial_student_entropy_nats', 'entropy_gap_abs_nats', 'curvature_deg',
        'rsa_rho_to_initial', 'linear_cka_to_initial', 'neighbor_overlap_k16', *DISTANCES
    }
    probes = defaultdict(dict)
    for metric in payload['metrics']:
        if metric['kind']!='analysis' or metric['name'] not in by_name:
            continue
        for variant in metric['variants']:
            d=variant['dims']
            if d.get('role')!='student' or d.get('pool') not in ('fixed_base_rollout','live_rollout'):
                continue
            key='/'.join([d['pool'],d.get('anchor','all'),metric['name']])
            target=probes[d['split']]
            if key in target:
                raise ValueError(f'Duplicate series: {key}')
            target[key]=[p[:4] for p in variant['points']]
    return dict(online=[dict(step=r['step'],kl=r['forward_kl'],**r['metrics']) for r in training],
                probe=probes, steps=payload['meta']['monitor_steps'],
                eval=[{k:r[k] for k in ('step','split','samples','correct','truncated','extraction_failed','mean_at_12')} for r in stats])


def reading_view(explorer, stats, changes, verification, audit, hidden_rows, eval_rows, payload):
    by_split = {(r['split'],r['step']):r for r in stats}
    before, after = (by_split['heldout_probe',st] for st in (0,20))
    aime_before, aime_after = (by_split['aime24',st] for st in (0,20))
    comparisons = {c['split']:c for c in changes}
    def interval(split):
        lo,hi=comparisons[split]['paired_ci95']
        return f'{100*lo:+.2f} 至 {100*hi:+.2f}'

    with (RUN/'evaluation/all_samples.csv').open() as stream:
        samples = [row for row in csv.DictReader(stream) if row['split']=='heldout_probe']
    diagnostics = []
    cell_correct = {}
    for st,record in ((0,before),(20,after)):
        selected=[row for row in samples if int(row['step'])==st]
        assert len(selected)==record['samples']
        recovered=sum(row['extraction_failed']=='False' for row in selected)
        passed=sum(row['correct']=='True' and row['extraction_failed']=='False' for row in selected)
        joint=sum(row['extraction_failed']=='True' and row['truncated']=='True' for row in selected)
        assert passed==record['correct']
        counts=defaultdict(int)
        for row in selected:
            counts[row['problem_id']]+=int(row['correct']=='True')
        cell_correct[st]=counts
        diagnostics.append((int(statistics.median(int(row['response_length']) for row in selected)),
                            record['truncated'],record['extraction_failed'],f'{passed}/{recovered}（{passed/recovered:.1%}）',joint))
    base_diag,end_diag=diagnostics
    assert set(cell_correct[0])==set(cell_correct[20])
    delta=[cell_correct[20][k]-v for k,v in cell_correct[0].items()]
    detail_rows=[(label,base_diag[i],end_diag[i]) for i,label in enumerate(
        ['回答长度中位数（token）','达到 16,384 token 上限（次）','未能抽取最终答案（次）','抽取成功的回答中，答对比例'])]
    template=Template((HERE/'reading_report.html').read_text())
    source_start=explorer.index('<script>')+len('<script>')
    source_end=explorer.index('</script>',source_start)
    plotly=explorer[source_start:source_end]
    if 'plotly.js' not in plotly[:150]:
        raise ValueError('Expected the archived Plotly bundle')
    explorer=explorer[:source_start]+'/*__SHARED_PLOTLY__*/'+explorer[source_end:]
    charts=chart_series(payload,stats)
    return template.substitute(
        js=(HERE/'reading_charts.js').read_text(), plotly=plotly,
        charts=json.dumps(charts,ensure_ascii=False,separators=(',',':'),allow_nan=False),
        dm_base=f"{before['mean_at_12']:.0%}",dm_end=f"{after['mean_at_12']:.0%}",
        dm_delta=f"{abs(100*comparisons['heldout_probe']['delta']):g}",dm_ci=interval('heldout_probe'),
        fewer=sum(v<0 for v in delta),more=sum(v>0 for v in delta),same=delta.count(0),
        aime0=aime_before['correct'],aime20=aime_after['correct'],aime_n=aime_after['samples'],
        aime_delta=f"{comparisons['aime24']['delta']*100:+.2f}",aime_ci=interval('aime24'),
        accuracy_table=table(('步数','题集','答对 / 总回答','mean@12','截断','抽取失败'),eval_rows),
        failure_table=table(('DeepMath · 每轮 600 条回答','Base','第 20 步'),detail_rows),
        joint=end_diag[-1],nontruncated=end_diag[2]-end_diag[-1],
        base_recovered=f"{before['correct']/(before['samples']-before['extraction_failed']):.1%}",
        end_recovered=f"{after['correct']/(after['samples']-after['extraction_failed']):.1%}",
        l2_sequence='、'.join(f'{float(row[2]):.3f}' for row in hidden_rows if row[0] in (5,10,20)),
        l2_percent=f'{float(hidden_rows[-1][2]):.0%}',
        geometry_table=table(('步数','余弦距离','相对 L2','隐藏状态 NRMSE'),hidden_rows),
        metric_count=len(payload['metrics']), tokens=f"{audit['training']['tokens']:,}",
        reviewed=f"{audit['independently_regraded']:,}",checked=f"{audit['prompt_identity']['identical_empty_reference']:,}",
        all_parameters=f"{verification['trainable_parameters']:,}",
        sample_csv=bundled_csv('逐次评分 CSV',RUN/'evaluation/all_samples.csv'),
        geometry_csv=bundled_csv('逐层表征统计 CSV',RUN/'hidden/summary_all_steps.csv'),
        explorer=json.dumps(explorer,ensure_ascii=False).replace('<', r'\u003c'))


def build():
    source = RUN/'report/OPSD_report.html'
    document = source.read_text()
    marker = '<script>window.REPORT_DATA='
    start = document.index(marker) + len(marker)
    data, length = json.JSONDecoder().raw_decode(document[start:])
    verification = read(RUN/'verification.json')
    audit = read(RUN/'independent_audit.json')
    stats = verification['mean_at_12']
    assert [r['samples'] for r in stats] == [360, 600]*4
    assert audit['independently_regraded'] == 3840 and verification['optimizer_steps'] == 20
    assert data['meta']['monitor_steps'] == [0, 1, 5, 10, 20]
    new_metrics = []
    contexts = []
    eval_rows = []
    for split in ('aime24', 'heldout_probe'):
        records = [r for r in stats if r['split'] == split]
        contexts.append(dict(dims=dict(split=split,role='student',aggregation='mean_at_12'),
                             label=SPLITS[split],points=[scalar_point(r['step'],None,100*r['mean_at_12'],
                             r['samples'],r['samples'],'ok') for r in records]))
    for r in stats:
        eval_rows.append((r['step'],SPLITS[r['split']],f"{r['correct']} / {r['samples']}",f"{r['mean_at_12']:.2%}",
                          r['truncated'],r['extraction_failed']))
    new_metrics.append(entry('mean_at_12','独立采样平均正确率 mean@12','%','每题采样 12 次，分母为全部回答次数。',contexts))
    with (RUN/'hidden/summary_all_steps.csv').open() as stream:
        geometry = list(csv.DictReader(stream))
    last_layer = {}
    for name,(title,unit,note) in DISTANCES.items():
        groups = defaultdict(list)
        for r in geometry:
            if r['metric'] != name:
                continue
            step,layer,n = int(r['step']),int(r['layer']),int(r['count'])
            value = float(r['mean']) if n else None
            total = 50 if r['split']=='heldout_probe' else 4
            groups[r['split'],r['anchor']].append(scalar_point(step,layer,value,n,total,'ok' if n else 'missing'))
            if r['split']=='heldout_probe' and r['anchor']=='prompt_last' and layer==28:
                last_layer[step,name] = value
        variants = [dict(dims=dict(split=split,anchor=anchor,role='student',pool='fixed_base_rollout',
                        comparison='student_vs_initial_student'),label=f'{SPLITS[split]} / {anchor}',points=points)
                    for (split,anchor),points in sorted(groups.items())]
        new_metrics.append(entry(name,title,unit,note+' 冻结相同回答并逐位置对齐，缺失 anchor 从该位置均值中排除。',variants))
    new_metrics[0]['measured_steps'] = sorted({r['step'] for r in stats})
    hidden_rows = [(s, *(f'{last_layer[s,n]:.6g}' for n in DISTANCES)) for s in verification['monitor_steps']]
    changes = read(RUN/'evaluation/paired_change.json')['comparisons']
    data['metrics'].extend(new_metrics)
    meta = data['meta']
    meta['total_metrics'] = len(data['metrics'])
    meta['counts']['analysis'] += len(new_metrics)
    data['provenance']['full20_summary_sha256'] = {name:file_hash(RUN/name) for name in [
        'verification.json','independent_audit.json','hidden/summary_all_steps.csv','evaluation/all_samples.csv','evaluation/paired_change.json']}
    encoded = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    document = document[:start]+encoded+document[start+length:]
    document = document.replace("stepGrid=m.kind==='training'?DATA.meta.training_steps:DATA.meta.monitor_steps",
                                "stepGrid=m.measured_steps||(m.kind==='training'?DATA.meta.training_steps:DATA.meta.monitor_steps)")
    title = 'Qwen3-1.7B-Base · 全参数 OPSD 20 步实验报告'
    document = document.replace('<title>OPSD 实验全指标报告</title>',f'<title>{title}</title>')
    document = document.replace('`${DATA.meta.model} · checkpoint ${DATA.meta.selected_step} 实验报告`',json.dumps(title,ensure_ascii=False))
    document = document.replace("history.replaceState(null,'','#'+encodeURIComponent(m.id));",
                                "if(window.top===window)history.replaceState(null,'','#'+encodeURIComponent(m.id));")
    # Open the detailed explorer at the metric list when the reader requests it.
    document = document.replace('window.REPORT_READY=true;', """document.querySelector('[data-tab="metrics"]').click();window.REPORT_READY=true;""")
    rendered = reading_view(document, stats, changes, verification, audit, hidden_rows, eval_rows, data)
    target = HERE/'OPSD_full20_results.html'
    target.write_text(rendered)
    return target


if __name__=='__main__':
    print(build())
