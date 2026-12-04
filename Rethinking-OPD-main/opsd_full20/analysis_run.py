"""Full-checkpoint geometry on a frozen Base trajectory and per-question hidden displacement."""
import json
from pathlib import Path
import numpy as np
from analysis import extract as legacy
from analysis.common import source_hashes,step_dir
from analysis.evaluate import generation_record
from scripts.research.common import checkpoint_identity,digest,file_hash
from scripts.research.models import Model
from .common import ROOT,RUN,CFG,BASE,checkpoint,rows,prompt,write,write_rows
from .generation import combine

class FullModel(Model):
    def prompt(self,row,privileged=False):
        return self.tokenizer.encode(prompt(row['question'],row['privilege_text'] if privileged else ''),add_special_tokens=False)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.identity['template_hash']=digest(prompt('{question}'))
        self.identity['privilege_template_hash']=digest(prompt('{question}','{reference}'))
        # SDPA avoids a quadratic attention matrix in long-context diagnostics.
        self.model.set_attn_implementation('sdpa')

def historical_config():
    c=json.loads(next(ROOT.glob('results/20261028*/provenance/opsd/analysis_config.json')).read_text())
    c['run_id']='opsd_full20_8x4090'
    c['output_root']=str(RUN/'analysis')
    c['probe_root']=str(RUN/'new_probe')
    c['model']['path']=str(BASE)
    c['dataset']['input']=str(BASE.parent/'deepmath'/'*.parquet')
    c['dataset']['preparation_cache']=str(RUN/'data')
    c['monitor'].pop('reuse_pilot_inputs',None)
    c['monitor']['fixed_pool_source']='new Base rollout on the shared reference-slot prompt'
    c['monitor']['generation_seed']=CFG['seed']
    c['training']={**CFG,'learning_rate':CFG['lr'],'lora_rank':0,'lora_alpha':0,'pipeline_workdir':str(RUN)}
    c['monitor']['quality_gate']={'enabled':False}
    c['monitor']['schema_note']='Report all historical greedy diagnostics; primary capability metric is sampled mean@12.'
    c['table_format']='jsonl'
    c['analysis_source_hash']=file_hash(Path(__file__))
    c['distribution_scorer_hash']=file_hash(Path(__file__).with_name('score_trajectories.py'))
    return c

def records_for(model,kind,step):
    source={r['problem_id']:r for name in ['heldout_probe','train_probe'] for r in rows(RUN/'data'/f'{name}.jsonl')}
    rec=[]
    for output in combine(kind,step):
        row=source[output['problem_id']]
        pool='live_rollout' if kind=='live' else 'fixed_base_rollout'
        item=generation_record(model,row,historical_config()['monitor'],pool,step,output['seed'],output['response_ids'],
                               output['response_text'],output['truncated'])
        assert item['prompt_ids']==output['prompt_ids']
        item['decoding'].update(backend='vllm',temperature=output['temperature'],top_p=output['top_p'])
        rec.append(item)
    return rec

def freeze(c,model):
    root=Path(c['probe_root'])
    if (root/'complete.json').exists():return
    root.mkdir(exist_ok=True)
    fixed=records_for(model,'fixed',0)
    for row in fixed:
        row['anchor_membership']={a:a=='prompt_last' or row['response_length']>=int(a.split('_')[1]) for a in CFG['anchors']}
    write_rows(root/'fixed_pool.jsonl',fixed)
    for split in ('heldout_probe','train_probe'):
        write_rows(root/f'{split}.jsonl',rows(RUN/'data'/f'{split}.jsonl'))
    write_rows(root/'probe_manifest.jsonl',[dict(problem_id=r['problem_id'],prompt_hash=digest(r['prompt_ids']),response_hash=digest(r['response_ids'])) for r in fixed])
    write(root/'manifest.json',{'model':model.identity,'architecture':dict(blocks=len(model.layers()),hidden_size=model.model.config.hidden_size,vocab_size=model.model.config.vocab_size)})
    write(root/'complete.json',{'identity':{'sources':source_hashes(),'checkpoint_hash':checkpoint_identity(BASE)},
          'probe_manifest_hash':file_hash(root/'probe_manifest.jsonl'),'files':{p.name:file_hash(p) for p in root.glob('*.json*') if p.name!='complete.json'}})

def distances(base,current,scale,eps):
    b=np.asarray(base,dtype=np.float64)
    h=np.asarray(current,dtype=np.float64)
    norm=np.linalg.norm(b)
    denom=norm*np.linalg.norm(h)
    delta=np.linalg.norm(h-b)
    raw=delta/np.sqrt(b.size)
    return dict(hidden_cosine_distance_to_base=float(np.clip(1-np.dot(b,h)/(denom+eps),0,2)) if denom>0 else None,
                hidden_relative_l2_to_base=float(delta/(norm+eps)),hidden_rmse_raw_to_base=float(raw),
                hidden_nrmse_to_base=float(raw/(scale+eps)),sigma_0=float(scale))

def hidden(c,step):
    d0=step_dir(c,0)
    ds=step_dir(c,step)
    base_meta=json.loads((d0/'anchors.json').read_text())
    meta=json.loads((ds/'anchors.json').read_text())
    cohort=rows(Path(c['probe_root'])/'fixed_pool.jsonl')
    results=[]
    with np.load(d0/'anchors.npz') as b,np.load(ds/'anchors.npz') as h:
        for layer in range(1,29):
            for anchor in CFG['anchors']:
                initial={}
                current={}
                for split in ('heldout_probe','train_probe'):
                    key=f'student__fixed_base_rollout__{split}__{anchor}__layer{layer}'
                    assert (key in base_meta)==(key in meta)
                    if key not in meta:continue
                    left,right=base_meta[key],meta[key]
                    assert dict(zip(left['sample_ids'],left['position_indices']))==dict(zip(right['sample_ids'],right['position_indices']))
                    initial.update(zip(left['sample_ids'],b[key]))
                    current.update(zip(right['sample_ids'],h[key]))
                matrix=np.array(list(initial.values()),dtype=np.float64)
                sigma=np.sqrt(np.mean((matrix-matrix.mean(axis=0))**2)) if len(matrix) else None
                for row in cohort:
                    key=row['problem_id']
                    values=distances(initial[key],current[key],sigma,CFG['metric_eps']) if key in initial else dict(
                        hidden_cosine_distance_to_base=None,hidden_relative_l2_to_base=None,hidden_rmse_raw_to_base=None,hidden_nrmse_to_base=None,sigma_0=sigma)
                    results.append(dict(step=step,layer=layer,anchor=anchor,problem_id=key,split=row['split'],base_scale_n=len(initial),status='ok' if key in initial else 'missing_anchor',**values))
    root=RUN/'hidden'
    write_rows(root/f'step_{step:02d}.jsonl',results)
    if step==0:
        assert max(r[k] for r in results for k in ('hidden_cosine_distance_to_base','hidden_relative_l2_to_base','hidden_nrmse_to_base') if r[k] is not None)<1e-6
    else:
        assert any((r['hidden_relative_l2_to_base'] or 0)>0 for r in results)
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame=pd.DataFrame(results)
    frame.to_csv(root/f'step_{step:02d}.csv',index=False)
    keys=['hidden_cosine_distance_to_base','hidden_relative_l2_to_base','hidden_nrmse_to_base','hidden_rmse_raw_to_base']
    summary=frame.melt(id_vars=['step','anchor','layer','split'],value_vars=keys,var_name='metric')
    summary=summary.groupby(['step','anchor','layer','split','metric']).value.agg(['mean','std','count']).reset_index()
    from scipy.stats import t
    half=t.ppf(.975,summary['count']-1)*summary['std']/np.sqrt(summary['count'].clip(lower=1))
    summary['question_mean_ci95_low']=summary['mean']-half
    summary['question_mean_ci95_high']=summary['mean']+half
    summary.to_csv(root/f'summary_{step:02d}.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,key in zip(axes,keys[:3]):
        for a in CFG['anchors']:
            selected=summary[(summary.metric==key)&(summary.anchor==a)&(summary.split=='heldout_probe')]
            ax.plot(selected.layer,selected['mean'],label=a)
        ax.set(xlabel='Decoder layer',title=key.replace('hidden_','').replace('_to_base',''),ylabel='Mean distance')
    axes[-1].legend()
    fig.savefig(root/f'layer_anchor_{step:02d}.png',dpi=150)
    plt.close(fig)

def analyze(step):
    c=historical_config()
    if step==0:
        from .report import save_budgets
        history=[json.loads((RUN/f'step_{s:02d}'/'complete.json').read_text()) for s in range(1,CFG['steps']+1)]
        save_budgets(history)
    model=FullModel(checkpoint(step),str(step),device='cuda',dtype='bfloat16',prompt_mode='plain_completion')
    if step==0:freeze(c,model)
    live=records_for(model,'live',step)
    # Install experiment-local providers for the historical extractor in this process only.
    # It also constructs the independent Base adapter internally when step > 0.
    legacy.Model=FullModel
    def live_provider(adapter,questions,monitor,pool,optimizer_step,*args,**kwargs):
        assert adapter is model and optimizer_step==step and pool=='live_rollout'
        assert [r['problem_id'] for r in questions]==[r['problem_id'] for r in live]
        return live
    legacy.rollout_many=live_provider
    if not (step_dir(c,step)/'complete.json').exists():
        from .score_trajectories import parallel_scores
        fixed=rows(Path(c['probe_root'])/'fixed_pool.jsonl')
        legacy.trajectory_metrics=parallel_scores(step,model,c,fixed+live)
    legacy.extract(c,checkpoint(step),str(step),step,model=model)
    hidden(c,step)

if __name__=='__main__':
    import sys
    analyze(int(sys.argv[1]))
