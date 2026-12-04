"""Publish only fully scored checkpoints, keeping paired cases linked to raw evidence."""
import base64
import csv
import io
import json
import os
import random
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np

from opsd_full20.common import prompt
from .queue import CFG, OUT, RUN, SHARDS, STEPS, read, receipt, rows
from .work import folder, requests

REPORT=OUT/'results.html'
STYLE="""<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>*{box-sizing:border-box}body{font:16px/1.6 system-ui;color:#213e46;background:#f5f7f5;max-width:1480px;margin:auto;padding:2vw}a{color:#146b68}h1,h2,h3{line-height:1.35}table{border-collapse:collapse;background:white}td,th{border:1px solid #dae4df;padding:6px 10px;text-align:left}section,article{background:white;border:1px solid #dce5df;padding:14px;margin:12px 0;border-radius:6px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:52vh;overflow:auto;font:14px/1.5 monospace}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:14px}select{padding:6px;max-width:100%}img{width:100%;max-width:1000px}</style>"""


def save_text(path, text):
    temp=path.with_suffix(path.suffix+'.partial')
    temp.write_text(text)
    temp.replace(path)


def csv_out(path,records):
    if not records:raise ValueError(f'empty CSV {path}')
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(records[0]))
    writer.writeheader();writer.writerows(records)
    save_text(path,buf.getvalue())


def raw_path(step,role,i):
    if role=='student' and step in CFG['eval_steps']:
        return RUN/'generation'/f'{step:02d}_mean12'/f'{i+360:04d}.json'
    return folder(role,step)/f'{i:04d}.json'


def collect(step,role):
    values=[]
    for i,(q,j,seed,*_) in enumerate(requests(role,step)):
        p=raw_path(step,role,i);r=read(p)
        assert (r['problem_id'],r['sample'],r['seed'])==(q['problem_id'],j,seed)
        ids=r['response_ids']
        n=len(ids)-3
        repeat=1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/n if n>0 else None
        values.append(dict(index=i,id=q['problem_id'],sample=j,seed=str(seed),step=step,role=role,
                           correct=r['correct'],extracted=not r['extraction_failed'],length=r['response_length'],
                           truncated=r['truncated'],repeat=repeat,path=os.path.relpath(p,OUT)))
    assert len(values)==600
    return values


def stats(values):
    count=len(values);correct=sum(x['correct'] for x in values);e=sum(x['extracted'] for x in values)
    lengths=[x['length'] for x in values];repeat=[x['repeat'] for x in values if x['repeat'] is not None]
    return dict(step=values[0]['step'],role=values[0]['role'],samples=count,extracted=e,correct=correct,
                extraction_rate=e/count,conditional=correct/e if e else None,overall=correct/count,
                mean_length=np.mean(lengths),median_length=np.median(lengths),p90_length=np.percentile(lengths,90),
                truncated=sum(x['truncated'] for x in values)/count,mean_repeat=np.mean(repeat),repeat_valid=len(repeat))


def paired(before,after,label):
    diffs=defaultdict(list);gain=loss=0
    for a,b in zip(before,after,strict=True):
        assert (a['id'],a['sample'],a['seed'])==(b['id'],b['sample'],b['seed'])
        d=int(b['correct'])-int(a['correct']);diffs[a['id']].append(d);gain+=d==1;loss+=d==-1
    assert len(diffs)==50 and all(len(v)==12 for v in diffs.values())
    by_q=np.array([np.mean(diffs[k]) for k in sorted(diffs)])
    draws=np.random.default_rng(42).choice(by_q,(10000,50)).mean(axis=1)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(step=after[0]['step'],comparison=label,delta=by_q.mean(),lo=lo,hi=hi,gained=gain,lost=loss)


def sample_cases(pool,values):
    ordered=list(pool);random.Random(42).shuffle(ordered)
    counts=Counter();selected=[]
    while ordered and len(selected)<50:
        idx=min(ordered,key=lambda i:counts[values[i]['id']]);ordered.remove(idx)
        counts[values[idx]['id']]+=1;selected.append(idx)
    return selected


def case_page(step,sets,questions):
    labels=['Base 学生','Base 教师','当步学生','当步教师']
    groups={};index=[]
    for pos,label in [(0,'无特权 Base'),(1,'Base 教师')]:
        for gained in (True,False):
            name=label+(' 答错 → 当步教师答对' if gained else ' 答对 → 当步教师答错')
            eligible=[i for i,(a,b) in enumerate(zip(sets[pos],sets[3],strict=True))
                      if a['correct']!=b['correct'] and b['correct']==gained]
            groups[name]=sample_cases(eligible,sets[3])
            for i in eligible:
                x=sets[3][i]
                index.append(dict(step=step,comparison=name,id=x['id'],sample=x['sample'],seed=x['seed'],
                                  **{k:v[i]['path'] for k,v in zip(labels,sets)}))
    if step==20:
        groups['回查 0783、0813']=[783-360,813-360]
    outcomes=[Counter(x['id'] for x in vs if x['correct']) for vs in sets]
    cards={}
    for i in sorted(set().union(*groups.values())):
        x=sets[3][i];q=questions[x['id']];bodies=[]
        for label,values,counts in zip(labels,sets,outcomes):
            v=values[i];r=read(OUT/v['path'])
            bodies.append(dict(label=label,raw=v['path'],result='答对' if v['correct'] else '判错',
                               answer=r['extracted_answer'],tokens=v['length'],cut=v['truncated'],
                               count=counts[x['id']],text=r['response_text']))
        cards[i]=dict(id=x['id'],sample=x['sample'],seed=x['seed'],question=q['question'],truth=q['ground_truth'],
                      student_prompt=prompt(q['question']),teacher_prompt=prompt(q['question'],q['privilege_text']),bodies=bodies)
    data=json.dumps(dict(groups=groups,cards=cards),ensure_ascii=False).replace('<',r'\u003c')
    html=STYLE+f'<title>教师配对案例 · step {step}</title><a href="results.html">补充评测结果</a><h1>教师配对案例 · step {step}</h1><label>翻转方向 <select id="group"></select></label> <label>案例 <select id="sample"></select></label><div id="card"></div><script type="application/json" id="data">'+data+'</script>'
    html+="""<script>
const el=id=>document.getElementById(id),data=JSON.parse(el('data').textContent);
function node(tag,text){const e=document.createElement(tag);e.textContent=text;return e}
function show(){const c=data.cards[el('sample').value],root=el('card');root.replaceChildren();if(!c){root.textContent='该方向没有翻转案例。';return}
root.append(node('h2',c.id+' · 采样 '+c.sample),node('p','seed '+c.seed),node('pre',c.question),node('p','标准答案 '+c.truth));
for(const [name,k] of [['学生提示词','student_prompt'],['教师提示词（含本题参考解）','teacher_prompt']]){const box=document.createElement('details');box.append(node('summary',name),node('pre',c[k]));root.append(box)}
const grid=document.createElement('div');grid.className='grid';for(const b of c.bodies){const box=document.createElement('article'),link=node('a','原始 JSON');link.href=b.raw;
box.append(node('h3',b.label+' · '+b.result),node('p','抽取答案 '+(b.answer??'缺失')+' · '+b.tokens+' tokens · '+(b.cut?'截断':'未截断')+' · 同题 '+b.count+'/12'),link,node('pre',b.text));grid.append(box)}root.append(grid)}
function change(){const s=el('sample');s.replaceChildren();for(const i of data.groups[el('group').value]){const c=data.cards[i];s.add(new Option(c.id+' · '+c.sample,i))}show()}
for(const [k,v] of Object.entries(data.groups))el('group').add(new Option(k+'（展示 '+v.length+' 对）',k));el('group').onchange=change;el('sample').onchange=show;change();
</script>"""
    save_text(OUT/f'cases_{step:02d}.html',html)
    return index


def diagnostic_tables():
    from opsd_full20.analysis_run import distances
    from .work import config
    from analysis.common import step_dir
    c=config()
    base=step_dir(c,0)
    allmetrics=[];hidden=[];available=[]
    initial_meta=read(base/'anchors.json')
    with np.load(base/'anchors.npz',allow_pickle=False) as initial:
        for s in range(10,21):
            src=(RUN/'analysis/steps'/f'step_{s:06d}') if s in (10,20) else step_dir(c,s)
            if not (src/'complete.json').exists():continue
            available.append(s)
            for r in rows(src/'metrics.jsonl'):
                if r['split']=='heldout_probe':
                    allmetrics.append({k:r.get(k) for k in ('optimizer_step','role','pool','layer','anchor','metric','value','n_valid','status')})
            meta=read(src/'anchors.json')
            with np.load(src/'anchors.npz',allow_pickle=False) as cur:
                for k,m in initial_meta.items():
                    if m['role']!='student':continue
                    assert meta[k]['sample_ids']==m['sample_ids']
                    a=initial[k].astype(float);b=cur[k];scale=np.sqrt(np.mean((a-a.mean(axis=0))**2))
                    per=[distances(x,y,scale,CFG['metric_eps']) for x,y in zip(a,b,strict=True)]
                    for field in ('hidden_cosine_distance_to_base','hidden_relative_l2_to_base','hidden_rmse_raw_to_base','hidden_nrmse_to_base'):
                        vals=[d[field] for d in per if d[field] is not None]
                        hidden.append(dict(step=s,layer=m['layer'],anchor=m['anchor'],metric=field,n=len(vals),mean=np.mean(vals) if vals else None))
    csv_out(OUT/'diagnostics.csv',allmetrics);csv_out(OUT/'hidden_distances.csv',hidden)
    online=[]
    with (RUN/'train/rollout_lengths.csv').open() as stream:
        lengths={int(row.pop('step')):row for row in csv.DictReader(stream)}
    for r in rows(RUN/'train/metrics.jsonl'):
        if 10<=r['step']<=20:
            online.append(dict(update_step=r['step'],rollout_policy_step=r['step']-1,
                               **lengths[r['step']],**r['budget'],**r['metrics']))
    csv_out(OUT/'online.csv',online)
    return available


def chart(summary):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter
    fig=Figure(figsize=(10,3.5),layout='constrained')
    for ax,field,name in zip(fig.subplots(1,3),['extraction_rate','conditional','overall'],['Extraction','Correct | extracted','Overall accuracy']):
        for role in ('teacher','student'):
            rr=[r for r in summary if r['role']==role]
            ax.plot([r['step'] for r in rr],[r[field] for r in rr],marker='o',label=role)
        ax.set(xlabel='Step',title=name,ylim=(0,1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend()
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=125)
    return '<img alt="师生在已评测节点的三个作答指标折线图" src="data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()+'">'


def html_table(headers,records):
    return '<table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in records)+'</tbody></table>'


def diagnostic_readout():
    with (OUT/'diagnostics.csv').open() as stream:
        metrics={(int(r['optimizer_step']),r['pool'],r['layer'],r['anchor'],r['metric']):r['value']
                 for r in csv.DictReader(stream) if r['role']=='student'}
    result=[]
    for step in sorted({key[0] for key in metrics}):
        for pool,label in [('fixed_base_rollout','冻结 Base'),('live_rollout','学生贪心')]:
            fields=[('','','student_entropy_nats'),('','','teacher_entropy_nats'),('','','kl_teacher_student_nats'),
                    ('','','token_top16_overlap'),('28','','curvature_deg'),('28','prompt_last','linear_cka_to_initial'),
                    ('28','prompt_last','rsa_rho_to_initial')]
            vals=[metrics.get((step,pool,*f)) for f in fields]
            result.append([step,label,*[f'{float(v):.4f}' if v else '—' for v in vals]])
    return html_table(['步','前缀','学生熵','教师熵','KL(教师‖学生)','Top-16 重叠','末层曲率 (°)','末层 CKA','末层 RSA'],result)


def publish(stage):
    questions={q['problem_id']:q for q in rows(RUN/'data/heldout_probe.jsonl')}
    steps=sorted(s for s in STEPS if all(receipt(f'teacher-{s:02d}-{j}').exists() for j in range(SHARDS))
                 and (s in CFG['eval_steps'] or all(receipt(f'student-{s:02d}-{j}').exists() for j in range(SHARDS))))
    assert {0,20}<=set(steps)
    result={};summary=[];comparisons=[];allcases=[];sample_index=[]
    for s in steps:
        for role in ('student','teacher'):
            v=collect(s,role);result[s,role]=v;summary.append(stats(v));sample_index.extend(v)
        a,b=result[s,'student'],result[s,'teacher']
        comparisons.append(paired(a,b,'同一步教师 − 学生'))
        for role in ('student','teacher'):
            comparisons.append(paired(result[0,role],result[s,role],role+' − 同条件 Base'))
        allcases.extend(case_page(s,[result[0,'student'],result[0,'teacher'],a,b],questions))
    csv_out(OUT/'summary.csv',summary);csv_out(OUT/'paired.csv',comparisons)
    csv_out(OUT/'samples.csv',sample_index)
    if allcases:csv_out(OUT/'flips.csv',allcases)
    diagnostics=diagnostic_tables()
    links=' · '.join(f'<a href="cases_{s:02d}.html">step {s}</a>' for s in [20,*sorted(set(steps)-{20})])
    headers=['步','角色','抽取成功率','抽取后正确率','总正确率','平均长度','P50','P90','截断率','平均重复率']
    def pct(v):return '—' if v is None else f'{v:.2%}'
    html=STYLE+'<title>OPSD 留出题补充评测</title><h1>OPSD 教师独立作答 · 留出 50 题</h1>'
    html+='<p>每个已测 checkpoint、每个角色各 600 条独立回答；每题 12 次。折线只连接已完成的节点。</p>'+chart(summary)
    html+=html_table(headers,[(r['step'],r['role'],pct(r['extraction_rate']),pct(r['conditional']),pct(r['overall']),
                              round(r['mean_length'],1),r['median_length'],round(r['p90_length'],1),pct(r['truncated']),pct(r['mean_repeat'])) for r in summary])
    html+='<h2>按题配对的正确率差</h2>'+html_table(['步','比较','差值','95% 配对区间','错变对','对变错'],
         [(r['step'],r['comparison'],pct(r['delta']),pct(r['lo'])+' 至 '+pct(r['hi']),r['gained'],r['lost']) for r in comparisons])
    html+='<h2>教师翻转案例</h2>'+links+'<p>每个方向展示最多 50 对，完整索引见 flips.csv。</p>'
    html+='<h2>逐步诊断</h2><p>已汇总节点 '+', '.join(map(str,diagnostics))+'。diagnostics.csv 按固定或当步前缀、角色、层和 anchor 列出指标；hidden_distances.csv 统一使用留出题的 Base 尺度。</p>'
    html+=diagnostic_readout()
    names=['summary','paired','samples','diagnostics','hidden_distances','online']+(['flips'] if allcases else [])
    html+=' · '.join(f'<a href="{s}.csv">{s}.csv</a>' for s in names)
    save_text(REPORT,html)
    return dict(stage=stage,steps=steps,diagnostic_steps=diagnostics,observations=len(sample_index))
