"""Independently verify lineage, token supervision, paired sampling, verdicts and fixed probes."""
from collections import Counter,defaultdict
import csv
import itertools
import math
import statistics
import numpy as np
from scripts.research.common import file_hash
from opsd_full20.generation import grade_answer
from .common import BASE, CFG, METHODS, OPSD, OUT, checkpoint, root, rows, read, write
from .generate import bind


def check_train(method,tok,through_step=20):
    from .common import prompt
    dest=root(method);questions={r['problem_id']:r for r in rows(OPSD/'data/train.jsonl')}
    schedule=read(OPSD/'schedule.json');base_sha=read(dest/'base_reuse.json')['model_sha256']
    sha=base_sha;history=[]
    assert 1<=through_step<=len(schedule)==20
    for step,keys in enumerate(schedule[:through_step],1):
        d=dest/f'step_{step:02d}';receipt=read(d/'complete.json')
        samples=rows(d/'training_examples.jsonl')
        assert receipt['method']==method and receipt['step']==receipt['optimizer_updates']==step
        repeats=1 if method=='sft' else 8
        assert receipt['unique_question_ids']==keys and Counter(r['problem_id'] for r in samples)==Counter({k:repeats for k in keys})
        assert receipt['total_parameters']==receipt['trainable_parameters']==1720574976
        assert receipt['activation_checkpointing'] and receipt['source_sha256']==sha
        assert receipt['sequences']==len(samples)==8*repeats
        assert receipt['optimized_tokens']==sum(len(s['response_ids']) for s in samples)
        assert len(list(d.glob('rank*.pt')))==8
        assert math.isfinite(receipt['grad_norm'])
        group_rewards=defaultdict(list)
        for s in samples:
            q=questions[s['problem_id']]
            assert s['checkpoint_sha256']==sha and s['prompt_ids']==tok.encode(prompt(q['question']),add_special_tokens=False)
            if method=='sft':
                target=tok.encode(q['privilege_text'],add_special_tokens=False)
                if target[-1]!=tok.eos_token_id:target.append(tok.eos_token_id)
                assert s['response_ids']==target and s['sample']==0
            else:
                assert s['source_step']==step-1 and s['response_length']==len(s['response_ids'])
                assert tok.decode(s['response_ids'],skip_special_tokens=True)==s['response_text']
                verdict=grade_answer(s['response_text'],q,s['truncated'])
                assert s['reward']==float(verdict['correct'])
                group_rewards[s['problem_id']].append(s['reward'])
        if method=='grpo':
            assert all(sorted(s['sample'] for s in samples if s['problem_id']==k)==list(range(8)) for k in keys)
            for s in samples:
                reward=group_rewards[s['problem_id']]
                expected=(s['reward']-statistics.mean(reward))/(statistics.stdev(reward)+1e-6)
                assert math.isclose(s['advantage'],expected,abs_tol=2e-6)
            assert math.isclose(receipt['metrics']['reward'],sum(sum(v) for v in group_rewards.values())/64)
        sha=file_hash(checkpoint(method,step)/'model.safetensors')
        assert sha==receipt['policy_sha256']
        history.append(receipt)
    return history


def audit_eval(method,tok):
    from .common import prompt
    dest=root(method);gen=bind(method)
    samples=[];stats=[]
    for step in CFG['eval_steps']:
        d=dest/'generation'/f'{step:02d}_mean12'
        expected=gen.requests_for('mean12',step)
        sha=read(dest/f'step_{step:02d}/complete.json')['policy_sha256'] if step else read(dest/'base_reuse.json')['model_sha256']
        assert read(d/'complete.json')['checkpoint_sha256']==sha
        grouped=defaultdict(list)
        for i,(q,j,seed,temp,top_p,cap) in enumerate(expected):
            r=read(d/f'{i:04d}.json')
            assert (r['source_step'],r['checkpoint_sha256'],r['problem_id'],r['sample'],r['seed'],r['temperature'],r['top_p'],r['max_tokens'])==(step,sha,q['problem_id'],j,seed,temp,top_p,cap)
            assert r['prompt_ids']==tok.encode(prompt(q['question']),add_special_tokens=False)
            assert r['ground_truth']==q['ground_truth'] and r['response_length']==len(r['response_ids'])
            assert tok.decode(r['response_ids'],skip_special_tokens=True)==r['response_text']
            status=grade_answer(r['response_text'],q,r['truncated'])
            assert all(r[k]==status[k] for k in ('correct','extracted_answer','extraction_failed'))
            row={k:r[k] for k in ('split','problem_id','sample','seed','response_length','correct','truncated','extraction_failed','ground_truth','extracted_answer')}
            row.update(method=method,step=step);samples.append(row);grouped[q['split']].append(row)
        for split,g in grouped.items():
            summary=read(dest/'evaluation'/f'{step:02d}_{split}.json')
            for k in ('correct','truncated','extraction_failed'): assert summary[k]==sum(r[k] for r in g)
            assert summary['samples']==len(g) and summary['mean_at_12']==summary['correct']/len(g)
            sums=defaultdict(int)
            for r in g:sums[r['problem_id']]+=r['correct']
            assert dict(sums)==summary['correct_out_of_12_by_question']
            assert set(Counter(r['problem_id'] for r in g).values())=={12}
            stats.append(dict(summary,method=method,split=split,step=step,median_response_tokens=statistics.median(r['response_length'] for r in g)))
    return samples,stats


def geometry_audit(method):
    dest=root(method)
    hashes={}
    for step in CFG['monitor_steps']:
        d=dest/'analysis/steps'/f'step_{step:06d}';receipt=read(d/'complete.json')
        assert receipt['identity']['step']==step and receipt['identity']['probe_manifest_hash']==file_hash(OPSD/'new_probe/probe_manifest.jsonl')
        for name in ('metrics.jsonl','curvature.jsonl','distributions.jsonl','anchors.npz','anchors.json'):
            assert file_hash(d/name)==receipt['files'][name]
        valid=rows(dest/'hidden'/f'step_{step:02d}.jsonl')
        assert len(valid)==54*28*3
        same=rows(OPSD/'hidden'/f'step_{step:02d}.jsonl')
        for a,b in zip(valid,same,strict=True):
            assert all(a[k]==b[k] for k in ['step','layer','anchor','problem_id','split','base_scale_n','status','sigma_0'])
        if not step:
            assert max(r['hidden_relative_l2_to_base'] or 0 for r in valid)<1e-7
        hashes[str(step)]=file_hash(d/'complete.json')
    return hashes


def paired(stats):
    lookup={(r['method'],r['step'],r['split']):r for r in stats}
    results=[]
    for split in ('heldout_probe','aime24'):
        for a,b in [('base','opsd'),('base','sft'),('base','grpo'),('opsd','sft'),('opsd','grpo'),('sft','grpo')]:
            baseline=lookup['opsd' if a=='base' else a,0 if a=='base' else 20,split]['correct_out_of_12_by_question']
            current=lookup[b,20,split]['correct_out_of_12_by_question']
            assert set(baseline)==set(current)
            diffs=np.asarray([(current[k]-baseline[k])/12 for k in sorted(baseline)])
            rng=np.random.default_rng(42);boot=diffs[rng.integers(len(diffs),size=(10000,len(diffs)))].mean(axis=1)
            results.append(dict(split=split,reference=a,method=b,delta=float(diffs.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                                improved=int((diffs>0).sum()),same=int((diffs==0).sum()),worse=int((diffs<0).sum())))
    return results


def audit():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    history={};allrows=[];stats=[];geometry={}
    for method in METHODS:
        history[method]=check_train(method,tok)
        s,report=audit_eval(method,tok);stats.extend(report);allrows.extend(s)
        geometry[method]=geometry_audit(method)
    with (OPSD/'evaluation/all_samples.csv').open() as stream:
        existing=list(csv.DictReader(stream))
    relevant=list(allrows[0])
    for raw in existing:
        row=dict(raw,method='opsd')
        for k in ('correct','truncated','extraction_failed'):row[k]=row[k]=='True'
        for k in ('step','response_length','sample','seed'):row[k]=int(row[k])
        allrows.append({k:row[k] for k in relevant})
    for s in CFG['eval_steps']:
        for split in ['aime24','heldout_probe']:
            data=[r for r in allrows if r['method']=='opsd' and r['step']==s and r['split']==split]
            stats.append(dict(read(OPSD/'evaluation'/f'{s:02d}_{split}.json'),method='opsd',step=s,split=split,
                              median_response_tokens=statistics.median(r['response_length'] for r in data)))
    with (OUT/'all_scores.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=relevant);w.writeheader();w.writerows(allrows)
    reference={(r['step'],r['split'],r['problem_id'],r['sample']):r['seed'] for r in allrows if r['method']=='opsd'}
    assert len(reference)==3840 and len(allrows)==11520 and all(reference[r['step'],r['split'],r['problem_id'],r['sample']]==r['seed'] for r in allrows)
    baseline={(r['split'],r['problem_id'],r['sample']):r['correct'] for r in allrows if r['step']==0 and r['method']=='opsd'}
    assert all(baseline[r['split'],r['problem_id'],r['sample']]==r['correct'] for r in allrows if r['step']==0)
    summary=dict(new_training={m:dict(updates=len(h),sequences=sum(r['sequences'] for r in h),optimized_tokens=sum(r['optimized_tokens'] for r in h),
                 rollout_tokens=sum(r['rollout_tokens'] for r in h),trainable_parameters=h[-1]['total_parameters']) for m,h in history.items()},
                 new_mean12_generations=5760,shared_base_generations=960,new_greedy_generations=432,geometry=geometry,stats=stats,paired=paired(stats))
    write(OUT/'scientific_audit.json',summary)
    return summary
