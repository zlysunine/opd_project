"""Isolated single-GPU workers and CPU preflight/publishing."""
import os
import sys
from functools import lru_cache
from pathlib import Path

from opsd_full20.common import prompt, write_rows
from opsd_full20 import generation
from .queue import BASE, CFG, OUT, RUN, SHARDS, STEPS, checkpoint, read, receipt, rows, tasks, write


@lru_cache(None)
def requests(role, step):
    kind='live' if role=='greedy' else 'mean12'
    return [r for r in generation.requests_for(kind,step) if r[0]['split']=='heldout_probe']


def weight_hash(step):
    if step==0:
        return read(RUN/'step_01/complete.json')['source_sha256']
    return read(RUN/f'step_{step:02d}/complete.json')['policy_sha256']


def input_text(q,role):
    return prompt(q['question'],q['privilege_text'] if role=='teacher' else '')


def folder(role,step):
    return OUT/'generation'/f'{step:02d}_{role}'


def check_assignment():
    from .guard import cgroup,smi
    uuid=os.environ['CUDA_VISIBLE_DEVICES']
    units=[part for part in cgroup(os.getpid()) if part.startswith('opsd-val-') and part.endswith('.service')]
    if len(units)!=1:
        raise RuntimeError('GPU workers require their assigned evaluation unit')
    for device,pid in smi('gpu_uuid,pid','compute-apps'):
        if device==uuid and units[0] not in cgroup(int(pid)):
            raise RuntimeError('GPU was claimed before model initialization')


def generate(role,step,shard):
    from transformers import AutoTokenizer
    from unittest.mock import patch
    from scripts.research.common import file_hash
    expected=requests(role,step)
    sha=weight_hash(step)
    assert sha==file_hash(checkpoint(step)/'model.safetensors')
    by_question={r[0]['question']:input_text(r[0],role) for r in expected}
    replicas=1 if role=='greedy' else SHARDS
    check_assignment()
    with patch.object(generation,'RUN',OUT),patch.object(generation,'requests_for',return_value=expected),patch.object(generation,'prompt',side_effect=by_question.__getitem__):
        generation.worker(role,step,shard,replicas,sha)
    tok=AutoTokenizer.from_pretrained(checkpoint(step),local_files_only=True)
    count=0
    for i in range(shard,len(expected),replicas):
        q,j,seed,temp,top_p,limit=expected[i]
        path=folder(role,step)/f'{i:04d}.json'
        r=read(path)
        text=input_text(q,role)
        assert (r['split'],r['problem_id'],r['sample'],r['seed'],r['temperature'],r['top_p'],r['max_tokens'],r['source_step'],r['checkpoint_sha256'])==('heldout_probe',q['problem_id'],j,seed,temp,top_p,limit,step,sha)
        assert r['prompt_ids']==tok.encode(text,add_special_tokens=False)
        assert r['response_length']==len(r['response_ids']) and r['response_text']==tok.decode(r['response_ids'],skip_special_tokens=True)
        verdict=generation.grade_answer(r['response_text'],q,r['truncated'])
        assert all(r[k]==verdict[k] for k in ('correct','extraction_failed','extracted_answer'))
        r.update(role=role,prompt_text=text)
        write(path,r)
        count+=1
    return dict(role=role,step=step,shard=shard,samples=count,weight_sha256=sha)


def config():
    from opsd_full20.analysis_run import historical_config
    c=historical_config()
    c.update(output_root=str(OUT/'analysis'),probe_root=str(OUT/'probe'),run_id='opsd_heldout50_supplement')
    c['monitor'].update(optimizer_steps=[0,*range(10,21)],train_probe_n=0,heldout_probe_n=50)
    return c


def prepare_geometry():
    """Project the archived step-zero baseline onto the 50 frozen question IDs."""
    import numpy as np
    from analysis.common import source_hashes,step_dir
    from scripts.research.common import digest,file_hash
    c=config()
    parent=RUN/'new_probe';p=Path(c['probe_root'])
    frozen=read(parent/'complete.json')
    assert frozen['identity']['sources']==source_hashes()
    for name,sha in frozen['files'].items():
        assert file_hash(parent/name)==sha
    fixed=[r for r in rows(parent/'fixed_pool.jsonl') if r['split']=='heldout_probe']
    held=rows(parent/'heldout_probe.jsonl')
    assert len(fixed)==len(held)==50 and all(r['privilege_text'].strip() for r in held)
    write_rows(p/'fixed_pool.jsonl',fixed);write_rows(p/'heldout_probe.jsonl',held)
    write_rows(p/'train_probe.jsonl',[])
    write(p/'manifest.json',read(parent/'manifest.json'))
    manifest=[r for r in rows(parent/'probe_manifest.jsonl') if r['problem_id'] in {v['problem_id'] for v in held}]
    write_rows(p/'probe_manifest.jsonl',manifest)
    write(p/'complete.json',dict(identity=frozen['identity'],probe_manifest_hash=file_hash(p/'probe_manifest.jsonl'),
              files={x.name:file_hash(x) for x in p.glob('*.json*') if x.name!='complete.json'}))
    src=RUN/'analysis/steps/step_000000'
    dest=step_dir(c,0);dest.mkdir(parents=True,exist_ok=True)
    original=read(src/'complete.json')
    for name in ('anchors.npz','anchors.json','curvature.jsonl'):
        assert file_hash(src/name)==original['files'][name]
    anchors={k:v for k,v in read(src/'anchors.json').items() if '__heldout_probe__' in k}
    with np.load(src/'anchors.npz',allow_pickle=False) as pack:
        np.savez_compressed(dest/'anchors.npz',**{k:pack[k] for k in anchors})
    write(dest/'anchors.json',anchors)
    write_rows(dest/'curvature.jsonl',[r for r in rows(src/'curvature.jsonl') if r['split']=='heldout_probe'])
    write(dest/'complete.json',dict(derived_from=str(src),source_receipt=file_hash(src/'complete.json'),
                cohort='heldout_probe',identity=dict(config_hash=digest(c),sources=source_hashes()),
                files={n:file_hash(dest/n) for n in ('anchors.npz','anchors.json','curvature.jsonl')}))


def geometry(step):
    from unittest.mock import patch
    from opsd_full20.analysis_run import FullModel
    from analysis import extract
    from analysis.evaluate import generation_record
    from analysis.common import step_dir
    c=config()
    model=FullModel(checkpoint(step),str(step),device='cuda',dtype='bfloat16',prompt_mode='plain_completion')
    selected=requests('greedy',step)
    live=[]
    for i,(q,*_) in enumerate(selected):
        r=read(folder('greedy',step)/f'{i:04d}.json')
        rec=generation_record(model,q,c['monitor'],'live_rollout',step,r['seed'],r['response_ids'],r['response_text'],r['truncated'])
        assert rec['prompt_ids']==r['prompt_ids']
        rec['decoding'].update(backend='vllm',temperature=r['temperature'],top_p=r['top_p'])
        live.append(rec)
    with patch.object(extract,'Model',FullModel),patch.object(extract,'rollout_many',return_value=live):
        extract.extract(c,checkpoint(step),str(step),step,model=model)
    target=step_dir(c,step)
    assert len(rows(target/'distributions.jsonl'))==100
    return dict(step=step,path=str(target),questions=50)


def preflight():
    from transformers import AutoTokenizer
    from scripts.research.common import file_hash
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    frozen={(r[0]['problem_id'],r[1],r[2]) for r in requests('student',0)}
    assert len(frozen)==600
    for step in STEPS:
        assert file_hash(checkpoint(step)/'model.safetensors')==weight_hash(step)
        expected=requests('teacher',step)
        assert {(q['problem_id'],j,seed) for q,j,seed,*_ in expected}==frozen
        for q,_,_,_,_,_ in expected[::12]:
            assert q['privilege_text'].strip() and len(tok.encode(input_text(q,'teacher'),add_special_tokens=False))<=CFG['max_teacher_prompt_length']
        if step in CFG['eval_steps']:
            for i,(q,j,seed,temp,top_p,limit) in enumerate(expected,360):
                r=read(RUN/'generation'/f'{step:02d}_mean12'/f'{i:04d}.json')
                assert (r['problem_id'],r['sample'],r['seed'],r['temperature'],r['top_p'],r['max_tokens'],r['checkpoint_sha256'])==(q['problem_id'],j,seed,temp,top_p,limit,weight_hash(step))
                assert r['prompt_ids']==tok.encode(input_text(q,'student'),add_special_tokens=False)
    prepare_geometry()
    return dict(steps=list(STEPS),teacher=7800,student=5400,greedy=450,frozen_questions=50)


def main(job):
    if job=='preflight':
        print(preflight(),flush=True)
        return
    if job not in {key for _,key in tasks()}:
        raise ValueError(job)
    parts=job.split('-')
    if parts[0]=='publish':
        from .results import publish
        result=publish(parts[1])
    else:
        gpu=os.environ['CUDA_VISIBLE_DEVICES']
        if not gpu.startswith('GPU-') or ',' in gpu:
            raise ValueError('One assigned GPU UUID is required')
        check_assignment()
        if parts[0]=='geometry':
            result=geometry(int(parts[1]))
        else:
            result=generate(parts[0],int(parts[1]),int(parts[2]))
    write(receipt(job),result)


if __name__=='__main__':
    main(sys.argv[1])
