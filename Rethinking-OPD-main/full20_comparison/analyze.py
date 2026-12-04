"""Matched frozen and greedy geometry, with no privileged branch for SFT/GRPO."""
from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import torch
from analysis import extract as legacy
from analysis.common import step_dir
from analysis.evaluate import generation_record
from analysis.distributions import TokenAccumulator,pair_token_metrics
from analysis.trajectory_distributions import PredictionStream,response_mask
from opsd_full20 import analysis_run as shared
from opsd_full20.run_experiment import environment
from scripts.research.common import file_hash,digest
from .common import BASE,CFG,OPSD,root,checkpoint,rows,read,write,write_rows
from .generate import bind


def config(method):
    c=shared.historical_config()
    scorer_hash=file_hash(Path(__file__))
    c.update(run_id=f'{method}_full20_8x4090',method=method,output_root=str(root(method)/'analysis'),
             probe_root=str(OPSD/'new_probe'),analysis_source_hash=scorer_hash,distribution_scorer_hash=scorer_hash)
    c['training']={**read(root(method)/'config.json'),'learning_rate':CFG['lr'],'pipeline_workdir':str(root(method))}
    c['monitor'].update(teacher_geometry_steps=[],compare_student_teacher=False,diagnostic_privileged_teacher=False)
    return c


def load_model(method,step):
    return shared.FullModel(checkpoint(method,step),str(step),device='cuda',dtype='bfloat16',prompt_mode='plain_completion')


@torch.inference_mode()
def score_row(current,initial,row,monitor):
    response=row['response_ids'];prompt=row['prompt_ids']
    assert prompt==initial.prompt(row)==current.prompt(row)
    mask=response_mask(response,current.tokenizer.eos_token_id,length=len(response))
    assert len(response)>0 and mask.all()
    prefill=monitor['distribution_prefill_chunk_size'];outer=monitor['distribution_forward_chunk_size'];inner=monitor['state_chunk_size']
    actor=PredictionStream(current,prompt,prefill)
    baseline=PredictionStream(initial,prompt,prefill) if initial is not current else None
    accumulator=TokenAccumulator()
    for begin in range(0,len(response),outer):
        tokens=response[begin:begin+outer]
        h=actor.prediction_hidden(tokens)
        h0=baseline.prediction_hidden(tokens) if baseline else h
        for start in range(0,len(tokens),inner):
            block=slice(start,start+inner)
            logp=current.model.get_output_embeddings()(h[block]).float().log_softmax(-1)
            logq=initial.model.get_output_embeddings()(h0[block]).float().log_softmax(-1) if baseline else logp
            vis=pair_token_metrics(logp,logq,monitor['token_top_ks'],monitor['overlap_top_k'])
            vals=dict(student_entropy_nats=vis['student_entropy_nats'],initial_student_entropy_nats=vis['teacher_entropy_nats'],
                      kl_to_initial_nats=vis['kl_student_teacher_nats'],entropy_gap_to_initial_signed_nats=vis['entropy_gap_signed_nats'],
                      entropy_gap_to_initial_abs_nats=vis['entropy_gap_abs_nats'],overlap_token_advantage_to_initial_nats=vis['overlap_token_advantage_nats'])
            vals.update({k+'_to_initial':v for k,v in vis.items() if k.startswith('token_top')})
            accumulator.update(vals,mask[begin+start:begin+start+logp.shape[0]].to(logp.device))
    means,sums,counts=accumulator.result()
    return dict(response_position='all_valid_tokens',distribution_scope='all_valid_tokens',aggregation='token_mean',
                temperature=1.,n_valid_tokens=len(response),response_length=len(response),metric_sums=sums,metric_token_counts=counts,**means)


def score_partition(method,step,path,rank):
    monitor=config(method)['monitor']
    current=load_model(method,step);initial=load_model(method,0) if step else current
    records=rows(path/f'input_{rank}.jsonl')
    out=[]
    for row in records:
        out.append(dict(pool=row['pool'],problem_id=row['problem_id'],result=score_row(current,initial,row,monitor)))
    write_rows(path/f'scores_{rank}.jsonl',out)


def score_all(method,step,model,records,c):
    if step==0:
        data=rows(OPSD/'analysis/steps/step_000000/distributions.jsonl')
        scores={}
        for r in data:
            keys=[k for k in r['metric_sums'] if 'to_initial' in k or k in ('student_entropy_nats','initial_student_entropy_nats')]
            item={k:r[k] for k in ('response_position','distribution_scope','aggregation','temperature','n_valid_tokens','response_length',*keys)}
            item.update({k:{n:r[k][n] for n in keys} for k in ('metric_sums','metric_token_counts')})
            scores[r['pool'],r['problem_id']]=item
    else:
        path=root(method)/'analysis/scores'/f'{step:02d}';path.mkdir(parents=True,exist_ok=True)
        partitions=[[] for _ in range(7)];loads=[0]*7
        for row in sorted(records,key=lambda r:-r['response_length']):
            i=loads.index(min(loads));partitions[i].append(row);loads[i]+=row['response_length']+256
        with ExitStack() as stack:
            procs=[]
            try:
                for i,part in enumerate(partitions):
                    write_rows(path/f'input_{i}.jsonl',part)
                    log=stack.enter_context((path/f'gpu_{i+1}.log').open('a'))
                    env=environment();env['CUDA_VISIBLE_DEVICES']=str(i+1)
                    procs.append(subprocess.Popen([sys.executable,'-m','full20_comparison.analyze',method,str(step),str(path),str(i)],env=env,stdout=log,stderr=subprocess.STDOUT))
                for p in procs:
                    if p.wait(): raise RuntimeError(f'Score partition failed: {path}')
            finally:
                for p in procs:
                    if p.poll() is None:p.terminate()
                for p in procs:p.wait()
        scores={(r['pool'],r['problem_id']):r['result'] for i in range(7) for r in rows(path/f'scores_{i}.jsonl')}
    assert set(scores)=={(r['pool'],r['problem_id']) for r in records}
    verified=False
    def lookup(adapter,row,monitor,initial):
        nonlocal verified
        result=scores[row['pool'],row['problem_id']]
        assert result['n_valid_tokens']==row['response_length']==len(row['response_ids'])
        if not verified:
            from math import isclose
            direct=score_row(adapter,initial,row,monitor)
            assert direct['metric_token_counts']==result['metric_token_counts']
            assert all(isclose(v,result['metric_sums'][k],rel_tol=1e-6,abs_tol=1e-6) for k,v in direct['metric_sums'].items())
            verified=True
        return result
    return lookup


def analyze(method,step):
    c=config(method);model=load_model(method,step)
    source={r['problem_id']:r for split in ('heldout_probe','train_probe') for r in rows(OPSD/'data'/f'{split}.jsonl')}
    live=[]
    for r in bind(method).combine('live',step):
        rec=generation_record(model,source[r['problem_id']],c['monitor'],'live_rollout',step,r['seed'],r['response_ids'],r['response_text'],r['truncated'])
        assert rec['prompt_ids']==r['prompt_ids']
        rec['decoding'].update(backend='vllm',temperature=r['temperature'],top_p=r['top_p'])
        live.append(rec)
    def provider(adapter,questions,monitor,pool,optimizer_step,*args,**kwargs):
        assert adapter is model and step==optimizer_step and pool=='live_rollout'
        assert [r['problem_id'] for r in questions]==[r['problem_id'] for r in live]
        return live
    legacy.Model=shared.FullModel;legacy.rollout_many=provider
    if not (step_dir(c,step)/'complete.json').exists():
        fixed=rows(OPSD/'new_probe/fixed_pool.jsonl')
        legacy.trajectory_metrics=score_all(method,step,model,fixed+live,c)
    legacy.extract(c,checkpoint(method,step),str(step),step,model=model)
    shared.RUN=root(method)
    shared.hidden(c,step)

if __name__=='__main__':
    method,step=sys.argv[1],int(sys.argv[2])
    if len(sys.argv)>3:
        score_partition(method,step,Path(sys.argv[3]),int(sys.argv[4]))
    else:analyze(method,step)
