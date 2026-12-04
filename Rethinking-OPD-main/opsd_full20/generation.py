"""Seeded vLLM requests. Each replica loads precisely one exported policy."""
import argparse
import hashlib
import json
import re
from .common import RUN, CFG, checkpoint, rows, prompt, write, write_rows

def requests_for(kind, step):
    if kind=='train':
        data = {r['problem_id']:r for r in rows(RUN/'data/train.jsonl')}
        questions=[data[k] for k in json.loads((RUN/'schedule.json').read_text())[step]]
        n,temp,top_p,limit=CFG['rollouts'],CFG['train_temperature'],CFG['train_top_p'],CFG['max_response_length']
    elif kind=='mean12':
        questions=rows(RUN/'data/aime24.jsonl')+rows(RUN/'data/heldout_probe.jsonl')
        n,temp,top_p,limit=CFG['eval_samples'],CFG['eval_temperature'],CFG['eval_top_p'],CFG['max_response_length']
    else:
        questions=rows(RUN/'data/heldout_probe.jsonl')+rows(RUN/'data/train_probe.jsonl')
        n,temp,top_p,limit=(1,1.,1.,CFG['geometry_window']) if kind=='fixed' else (1,0.,1.,CFG['max_response_length'])
    result=[]
    for q in questions:
        for j in range(n):
            # Paired evaluation randomness across checkpoints; distinct draws within a question.
            salt=f'{CFG["seed"]}/{kind}/{step if kind=="train" else 0}/{q["problem_id"]}/{j}'
            seed=int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8],'big')%(2**63-1)
            result.append((q,j,seed,temp,top_p,limit))
    assert len({r[2] for r in result})==len(result)
    return result

def grade_answer(text,q,truncated):
    from scripts.research.answer_protocol import evaluate_answer, extract_final_answer
    if q['split']!='aime24':
        return evaluate_answer(text,q['ground_truth'],truncated=truncated,row=q)
    parsed=extract_final_answer(text)
    answer=parsed['extracted_answer']
    integer=answer is not None and re.fullmatch(r'[0-9]{1,3}',answer) is not None
    return {**parsed, 'correct':bool(integer and not truncated and int(answer)==int(q['ground_truth'])),
            'valid_integer':integer,'verifier_revision':'aime24_ascii_0_999_v1'}

def worker(kind,step,rank,replicas,sha,request_limit=None):
    from vllm import LLMEngine,EngineArgs,SamplingParams
    from transformers import AutoTokenizer
    from analysis.vllm_generation import normalize_response
    root=RUN/'generation'/f'{step:02d}_{kind}'
    root.mkdir(exist_ok=True,parents=True)
    tasks=requests_for(kind,step)
    if request_limit is not None:
        tasks=tasks[:request_limit]
    model=checkpoint(step)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    pending={}
    for i in range(rank,len(tasks),replicas):
        q,j,seed,temp,top_p,limit=tasks[i]
        path=root/f'{i:04d}.json'
        ids=tok.encode(prompt(q['question']),add_special_tokens=False)
        assert 0<len(ids)<=CFG['max_prompt_length']
        if path.exists():
            old=json.loads(path.read_text())
            assert (old['checkpoint_sha256'],old['seed'],old['prompt_ids'],old['problem_id'],old['sample'])==(sha,seed,ids,q['problem_id'],j)
            continue
        pending[i]=(ids,q,j,seed,temp,top_p,limit)
    if not pending:return
    engine=LLMEngine.from_engine_args(EngineArgs(model=str(model),dtype='bfloat16',tensor_parallel_size=1,
                max_model_len=CFG['max_prompt_length']+CFG['max_response_length'],max_num_seqs=32,max_num_batched_tokens=4096,gpu_memory_utilization=.83,
                enable_prefix_caching=True,enforce_eager=True,generation_config='vllm',seed=42,disable_log_stats=True))
    for i,(ids,q,j,seed,temp,top_p,limit) in pending.items():
        params=SamplingParams(temperature=temp,top_p=top_p,top_k=-1,max_tokens=limit,seed=seed,
                              stop_token_ids=[tok.eos_token_id])
        engine.add_request(str(i),{'prompt_token_ids':ids},params)
    while engine.has_unfinished_requests():
        for req in engine.step():
            if not req.finished:continue
            i=int(req.request_id)
            ids,q,j,seed,temp,top_p,limit=pending.pop(i)
            out=req.outputs[0]
            resp,truncated=normalize_response(out.token_ids,tok.eos_token_id,out.finish_reason)
            assert len(resp)<=limit and resp and list(req.prompt_token_ids)==ids
            text=tok.decode(resp,skip_special_tokens=True)
            value=dict(problem_id=q['problem_id'],split=q['split'],sample=j,seed=seed,source_step=step,
                       checkpoint_sha256=sha,prompt_ids=ids,response_ids=resp,response_length=len(resp),
                       response_text=text,truncated=truncated,finish_reason=out.finish_reason,
                       temperature=temp,top_p=top_p,max_tokens=limit,ground_truth=q['ground_truth'])
            if kind!='train':
                value.update(grade_answer(text,q,truncated))
            write(root/f'{i:04d}.json',value)
    assert not pending

def combine(kind,step):
    expected=requests_for(kind,step)
    directory=RUN/'generation'/f'{step:02d}_{kind}'
    output=[json.loads((directory/f'{i:04d}.json').read_text()) for i in range(len(expected))]
    assert len({r['checkpoint_sha256'] for r in output})==1
    if kind=='train':
        write_rows(RUN/f'step_{step+1:02d}'/'rollouts.jsonl',output)
    if kind=='mean12':
        for split in ('heldout_probe','aime24'):
            group=[r for r in output if r['split']==split]
            ids=sorted({r['problem_id'] for r in group})
            by_id={}
            for k in ids:
                g=[r for r in group if r['problem_id']==k]
                assert sorted(r['sample'] for r in g)==list(range(12))
                by_id[k]=sum(r['correct'] for r in g)
            assert len(group)==(360 if split=='aime24' else 600)
            write(RUN/'evaluation'/f'{step:02d}_{split}.json',dict(checkpoint_sha256=group[0]['checkpoint_sha256'],
                  samples=len(group),questions=len(ids),correct=sum(by_id.values()),mean_at_12=sum(by_id.values())/len(group),
                  correct_out_of_12_by_question=by_id,extraction_failed=sum(r['extraction_failed'] for r in group),
                  truncated=sum(r['truncated'] for r in group)))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['train','mean12','fixed','live'])
    p.add_argument('step',type=int)
    p.add_argument('rank',type=int)
    p.add_argument('replicas',type=int)
    p.add_argument('sha256')
    p.add_argument('--request-limit',type=int)
    a=p.parse_args()
    worker(a.kind,a.step,a.rank,a.replicas,a.sha256,a.request_limit)
