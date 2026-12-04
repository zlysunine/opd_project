"""Build a portable, paired three-arm report from verified experiment outputs."""
import base64
import csv
import io
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from string import Template
import numpy as np
from scripts.research.common import file_hash
from scripts.research.build_metric_report import scalar_point, metric_entry, default_variant
from analysis.html_report import read_run,enrich
from opsd_full20.summary_html import DISTANCES,table,bundled_csv
from .common import HERE,ROOT,OUT,OPSD,CFG,METHODS,prompt,read,rows,write
from .verify import audit
from .case_atlas import build_case_atlases

ARMS=('opsd',*METHODS)
PROBES=('heldout_probe','train_probe')
def location(arm):return OPSD if arm=='opsd' else OUT/arm
def js_json(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')


def metrics_for(arm,stats):
    directory=location(arm)
    raw,prov,_=read_run(directory,20)
    hidden=defaultdict(lambda:defaultdict(list))
    exam=defaultdict(list)
    for step in CFG['monitor_steps']:
        with (directory/'hidden'/f'summary_{step:02d}.csv').open() as stream:
            for r in csv.DictReader(stream):
                if r['metric'] not in DISTANCES:continue
                n=int(r['count']);v=float(r['mean']) if n else None
                hidden[r['metric']][r['split'],r['anchor']].append(scalar_point(step,int(r['layer']),v,n,50 if r['split']=='heldout_probe' else 4,'ok' if n else 'missing'))
    for item in stats:
        if item['method']==arm:
            exam[item['split']].append(scalar_point(item['step'],None,100*item['mean_at_12'],item['samples'],item['samples'],'ok'))
    raw['metrics'].append(metric_entry('mean_at_12','analysis',[dict(dims=dict(method=arm,split=k,role='student',aggregation='mean_at_12'),points=ps) for k,ps in exam.items()]))
    for k,groups in hidden.items():
        raw['metrics'].append(metric_entry(k,'analysis',[dict(dims=dict(method=arm,split=split,role='student',anchor=a,pool='fixed_base_rollout'),points=ps)
                         for (split,a),ps in sorted(groups.items())]))
    for entry in raw['metrics']:
        for variant in entry['variants']:variant['dims']['method']=arm
    enriched=enrich(raw)
    return enriched,prov


def rsm_gallery():
    from matplotlib.figure import Figure
    gallery=[]
    for arm in ARMS:
        for step in (0,20):
            if step==0 and arm!='opsd':continue
            directory=location(arm)/'analysis/steps'/f'step_{step:06d}'
            for layer in (1,14,28):
                for anchor in CFG['anchors']:
                    for role in (('student','privileged_teacher') if arm=='opsd' else ('student',)):
                        f=directory/f'rsm_{role}__fixed_base_rollout__heldout_probe__{anchor}__layer{layer}.npz'
                        with np.load(f,allow_pickle=False) as pack:matrix=pack['rsm']
                        label='Base' if not step else arm.upper()
                        name=f'{label} / {role} / step {step} / {anchor} / layer {layer}'
                        fig=Figure(figsize=(4.7,3.5),layout='constrained');ax=fig.subplots()
                        im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm',interpolation='nearest')
                        ax.set(xlabel='Question index',ylabel='Question index',title=name);ax.title.set_fontsize(8);fig.colorbar(im,ax=ax)
                        buf=io.BytesIO();fig.savefig(buf,format='png',dpi=90)
                        gallery.append(dict(name=name,path='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()))
    return gallery


def paired_readout(results,split):
    arms=[r for r in results if r['split']==split and r['reference']=='base']
    observations=[]
    for r in arms:
        lo,hi=(v*100 for v in r['ci95'])
        direction='区间全在零以上' if lo>0 else ('区间全在零以下' if hi<0 else '区间包含零')
        observations.append(f"{r['method'].upper()} {r['delta']*100:+.2f} 个百分点（95% 区间 {lo:+.2f} 至 {hi:+.2f}，{direction}）")
    return '；'.join(observations)+'。'


def extraction_results(stats):
    from opsd_full20.generation import grade_answer
    result=[]
    def record(method,source,step,policy_step,samples,correct,extracted):
        assert 0<=correct<=extracted<=samples
        result.append(dict(method=method,source=source,step=step,policy_step=policy_step,
                           samples=samples,correct=correct,extracted=extracted,
                           extraction_rate=extracted/samples,
                           correct_per_extracted=correct/extracted if extracted else None,
                           overall_accuracy=correct/samples))

    for row in stats:
        record(row['method'],row['split'],row['step'],row['step'],row['samples'],
               row['correct'],row['samples']-row['extraction_failed'])
    for method in ARMS:
        for step in CFG['monitor_steps']:
            path=location(method)/'generation'/f'{step:02d}_live'
            batch=[read(p) for p in sorted(path.glob('[0-9][0-9][0-9][0-9].json'))]
            for split in PROBES:
                probe=[r for r in batch if r['split']==split]
                expected={r['problem_id'] for r in rows(OPSD/'data'/f'{split}.jsonl')}
                assert len(probe)==len(expected) and {r['problem_id'] for r in probe}==expected
                source='heldout_greedy' if split=='heldout_probe' else split
                record(method,source,step,step,len(probe),sum(r['correct'] for r in probe),
                       sum(not r['extraction_failed'] for r in probe))

    questions={r['problem_id']:r for r in rows(OPSD/'data/train.jsonl')}
    for method in ('opsd','grpo'):
        for step in range(1,CFG['steps']+1):
            path=location(method)/f'step_{step:02d}'
            batch=rows(path/('training_examples.jsonl' if method=='grpo' else 'rollouts.jsonl'))
            assert len(batch)==CFG['batch']*CFG['rollouts']
            correct=extracted=0
            for r in batch:
                assert r['source_step']==step-1
                verdict=grade_answer(r['response_text'],questions[r['problem_id']],r['truncated'])
                if method=='grpo':assert float(verdict['correct'])==r['reward']
                correct+=verdict['correct']
                extracted+=not verdict['extraction_failed']
            record(method,'online',step,step-1,len(batch),correct,extracted)
    return result


def training_teacher_prompts():
    questions = {q['problem_id']: q for q in rows(OPSD/'data/train.jsonl')}
    examples = []
    for step in range(1, CFG['steps'] + 1):
        receipt = read(OPSD/f'step_{step:02d}'/'complete.json')
        for qid in receipt['unique_question_ids']:
            q = questions[qid]
            reference = q['privilege_text']
            if not reference.strip():
                raise ValueError(f'Missing OPSD reference at step {step} for {qid}')
            examples.append(dict(step=step, id=qid, text=prompt(q['question'], reference)))
    return examples


def rate_preview(rows):
    """Show the default DeepMath curves in previews that do not execute scripts."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    cards = []
    metrics = [('extraction_rate', '抽取成功率'), ('correct_per_extracted', '抽取成功后的正确率'),
               ('overall_accuracy', '总正确率')]
    heldout = [r for r in rows if r['source'] == 'heldout_probe']
    for field, title in metrics:
        figure = Figure(figsize=(4.4, 2.9), layout='constrained')
        axis = figure.subplots()
        for arm, color, marker in zip(ARMS, ('#117c79', '#cc7732', '#476bb0'), ('o', 's', 'D')):
            series = sorted((r for r in heldout if r['method'] == arm), key=lambda r: r['step'])
            axis.plot([r['step'] for r in series], [r[field] for r in series], color=color,
                      marker=marker, markersize=4, label=arm.upper())
        axis.set(xticks=sorted({r['step'] for r in heldout}), ylim=(0, 1), yticks=[0, .25, .5, .75, 1],
                 xlabel='Step')
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis='y', color='#e4ebe7')
        axis.spines[['right', 'top']].set_visible(False)
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.23), ncol=3, frameon=False, fontsize=9)
        buf = io.BytesIO()
        figure.savefig(buf, format='png', dpi=140)
        image = base64.b64encode(buf.getvalue()).decode('ascii')
        cards.append(f'<figure class="figure"><h3>{title}</h3><img src="data:image/png;base64,{image}" '
                     f'alt="DeepMath 固定留出题上三种方法的{title}折线图"></figure>')
    return ''.join(cards)


def build(data):
    groups={};prov={};vectors={};orig=None;source_rows=defaultdict(int)
    wanted={'kl_to_initial_nats','student_entropy_nats','initial_student_entropy_nats','token_top16_overlap_to_initial',
            'overlap_token_advantage_to_initial_nats','kl_teacher_student_nats','kl_student_teacher_nats','teacher_entropy_nats',
            'linear_cka_to_initial','rsa_rho_to_initial','neighbor_overlap_k16','curvature_deg',*DISTANCES}
    for arm in ARMS:
        payload,sources=metrics_for(arm,data['stats']);prov[arm]=sources
        if orig is None:orig=payload
        for group, count in payload['meta']['source_rows'].items():source_rows[group]+=count
        target=defaultdict(dict)
        for entry in payload['metrics']:
            key=entry['id']
            if key not in groups:groups[key]={**entry,'variants':[]}
            groups[key]['variants'].extend(entry['variants'])
            if entry['kind']!='analysis' or entry['name'] not in wanted:continue
            for variant in entry['variants']:
                d=variant['dims']
                if d.get('role')!='student' or d.get('pool') not in ('fixed_base_rollout','live_rollout'):continue
                k='/'.join((d['pool'],d.get('anchor','all'),entry['name']))
                assert k not in target[d['split']]
                target[d['split']][k]=[point[:4] for point in variant['points']]
        vectors[arm]=target
    catalog=list(groups.values())
    for e in catalog:
        default_variant(e)
        if e['name']=='mean_at_12':
            e.update(title='独立采样平均正确率 mean@12',unit='%',measured_steps=CFG['eval_steps'],notes=['每题 12 次独立采样，分母包含全部回答。'])
        if e['name'] in DISTANCES:
            title,unit,note=DISTANCES[e['name']];e.update(title=title,unit=unit,notes=[note])
    plots=rsm_gallery()
    meta=dict(orig['meta']);meta['counts']={kind:sum(x['kind']==kind for x in catalog) for kind in ('training','analysis','distribution','curvature','behavior')}
    meta['settings']=dict(meta['settings'],rollouts='OPSD 和 GRPO 各 8；SFT 0（每题 1 条参考解）',loss_type='OPSD 前向 KL；SFT 交叉熵；GRPO 策略损失')
    meta['source_rows']=dict(source_rows)
    meta['model']=CFG['model']
    meta['total_metrics']=len(catalog);meta['scope']='三组全参数实验，共同 Base 与冻结探针。'
    from analysis.html_report import coverage,metric_plan
    explorer=dict(metrics=catalog,meta=meta,provenance=prov,gallery=plots,overview_image=None)
    meta['coverage']=coverage(explorer);meta['metric_plan']=metric_plan(explorer);meta['standalone']=True
    source=(OPSD/'report/OPSD_report.html').read_text()
    i=source.index('<script>')+len('<script>');j=source.index('</script>',i)
    plotly=source[i:j];assert 'plotly.js' in plotly[:150]
    template=(ROOT/'analysis/report_template.html').read_text()
    detailed=template.replace('/*__PLOTLY__*/','/*__SHARED_PLOTLY__*/').replace('/*__REPORT_DATA__*/','window.REPORT_DATA='+js_json(explorer)+';')
    detailed=detailed.replace("history.replaceState(null,'','#'+encodeURIComponent(m.id));","if(window.top===window)history.replaceState(null,'','#'+encodeURIComponent(m.id));")
    detailed=detailed.replace("stepGrid=m.kind==='training'?DATA.meta.training_steps:DATA.meta.monitor_steps","stepGrid=m.measured_steps||(m.kind==='training'?DATA.meta.training_steps:DATA.meta.monitor_steps)")
    detailed=detailed.replace('window.REPORT_READY=true;',"""document.querySelector('[data-tab="metrics"]').click();window.REPORT_READY=true;""")
    hist={}
    budgetrows=[]
    for m in ARMS:
        h=[read(location(m)/f'step_{i:02d}/complete.json') for i in range(1,21)]
        metrics=[dict(step=r['step'],grad_norm=r['grad_norm'],**r['metrics']) for r in h]
        if m=='opsd':
            for x,r in zip(metrics,h):x['kl']=r['forward_kl']
        hist[m]=metrics
        budgetrows.append((m.upper(),20,160,sum(r.get('sequences',r.get('rollouts',0)) for r in h),
            f"{sum(r['optimized_tokens'] for r in h):,}",f"{sum(r.get('rollout_tokens',r['optimized_tokens']) for r in h):,}",
            f"{sum(r.get('teacher_forward_tokens',0) for r in h):,}"))
    idx={(r['method'],r['step'],r['split']):r for r in data['stats']}
    scores=[];outcomes=[]
    for step in CFG['eval_steps']:
        for split in ('heldout_probe','aime24'):
            cells=[]
            for arm in ARMS:
                r=idx[arm,step,split]
                cells.append(f"{r['correct']}/{r['samples']}（{r['mean_at_12']:.2%}）")
                outcomes.append((arm.upper(),step,'DeepMath' if split=='heldout_probe' else 'AIME24',r['truncated'],r['extraction_failed'],r['median_response_tokens']))
            scores.append((step,'DeepMath' if split=='heldout_probe' else 'AIME24',*cells))
    pairedrows=[('DeepMath' if x['split']=='heldout_probe' else 'AIME24',x['reference'].upper()+' → '+x['method'].upper(),f"{100*x['delta']:+.2f}",
                 f"[{x['ci95'][0]*100:+.2f}, {x['ci95'][1]*100:+.2f}]",f"{x['improved']} / {x['same']} / {x['worse']}") for x in data['paired']]
    cards=''.join(f"""<div class="stat"><label>{m.upper()} · 第 20 步</label><strong>{idx[m,20,'heldout_probe']['mean_at_12']:.2%}</strong><small>DeepMath {idx[m,20,'heldout_probe']['correct']}/600 · AIME24 {idx[m,20,'aime24']['correct']}/360（{idx[m,20,'aime24']['mean_at_12']:.2%}）</small></div>""" for m in ARMS)
    base=idx['opsd',0,'heldout_probe'];base_aime=idx['opsd',0,'aime24']
    pairs=[r for r in data['paired'] if r['split']=='heldout_probe' and r['reference']=='base']
    conclusion='；'.join(f"{r['method'].upper()} {r['delta']*100:+.2f} 个百分点" for r in pairs)
    css=(HERE/'report.css').read_text()
    compact=[{k:r[k] for k in ('method','step','split','correct','samples','mean_at_12','truncated','extraction_failed','median_response_tokens')} for r in data['stats']]
    extraction=extraction_results(data['stats'])
    csv_path=OUT/'answer_extraction_by_step.csv'
    with csv_path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(extraction[0]))
        writer.writeheader()
        writer.writerows(extraction)
    build_case_atlases()
    teachers=training_teacher_prompts()
    cfg=Template((HERE/'comparison.html').read_text())
    html=cfg.substitute(css=css,plotly=plotly,rate_preview=rate_preview(extraction),conclusion=escape(conclusion),cards=cards,base=f"{base['mean_at_12']:.2%}",base_aime=f"{base_aime['mean_at_12']:.2%}",
        dm_readout=escape(paired_readout(data['paired'],'heldout_probe')),aime_readout=escape(paired_readout(data['paired'],'aime24')),
        scores=table(('步','评测集','OPSD','SFT','GRPO'),scores),outcomes=table(('方法','步','题集','截断数','抽取失败数','长度中位数'),outcomes),
        paired=table(('题集','对照 → 目标','差（百分点）','95% 配对区间','提高 / 持平 / 降低（题）'),pairedrows),
        budget=table(('方法','更新','不同题','训练序列','优化 token','生成 token','教师前向 token'),budgetrows),
        count=len(catalog),gallery=len(plots),csv=bundled_csv('下载三组逐次评分 CSV',OUT/'all_scores.csv'),
        extraction_csv=bundled_csv('下载三个指标与原始计数 CSV',csv_path),
        first_teacher=escape(teachers[0]['text']),
        series=js_json(dict(teachers=teachers,online=hist,probe=vectors,eval=compact,steps=CFG['monitor_steps'],extraction=extraction)),
        detailed=js_json(detailed),js=(HERE/'comparison.js').read_text())
    destination=HERE/'OPSD_SFT_GRPO_full20_results.html';tmp=destination.with_suffix('.html.partial')
    tmp.write_text(html);tmp.replace(destination)
    return destination


def finish():
    result=audit()
    target=build(result)
    write(OUT/'verification.json',dict(sft_updates=20,grpo_updates=20,independent_regrading_passed=True,new_capability_samples=5760,
              shared_base_mean12_samples=960,monitor_steps=CFG['monitor_steps'],report=target.name,report_sha256=file_hash(target),
              extraction_csv_sha256=file_hash(OUT/'answer_extraction_by_step.csv')))
    print('report complete',target,flush=True)
if __name__=='__main__':finish()
