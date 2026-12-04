"""Check exported policy and hidden/logit changes on the identical unprivileged prompt."""
import json, sys
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from .common import BASE, RUN, checkpoint, rows, prompt, write

def audit(step):
    key=rows(RUN/'data/train_probe.jsonl')[0]
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    ids=tokenizer.encode(prompt(key['question']),return_tensors='pt',add_special_tokens=False).cuda()
    observations=[]
    for location in (BASE,checkpoint(step)):
        m=AutoModelForCausalLM.from_pretrained(location,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
        with torch.inference_mode():
            z=m(ids,output_hidden_states=True,use_cache=False,logits_to_keep=1)
            observations.append([z.logits[0,-1].float().cpu(),z.hidden_states[-1][0,-1].float().cpu()])
        del z,m
        torch.cuda.empty_cache()
    distances=[float(torch.linalg.vector_norm(x-y)) for x,y in zip(*observations)]
    assert min(distances)>0
    write(RUN/f'step_{step:02d}'/'drift.json',dict(problem_id=key['problem_id'],prompt_ids=ids[0].tolist(),logits_l2=distances[0],last_hidden_l2=distances[1]))

def eval_speed_sample():
    from .run_experiment import environment,logrun,VLLM
    import time
    import numpy as np
    step=5
    sha=json.loads((RUN/'step_05/complete.json').read_text())['policy_sha256']
    env=environment()
    env['CUDA_VISIBLE_DEVICES']='0'
    start=time.monotonic()
    logrun([VLLM,'-m','opsd_full20.generation','mean12','5','0','1',sha,'--request-limit','12'],'aime24_speed_sample',env)
    elapsed=time.monotonic()-start
    data=[json.loads((RUN/'generation/05_mean12'/f'{i:04d}.json').read_text()) for i in range(12)]
    assert len({r['problem_id'] for r in data})==1 and all(r['split']=='aime24' for r in data)
    lengths=[r['response_length'] for r in data]
    write(RUN/'aime24_speed_sample.json',dict(step=5,requests=12,gpus=1,max_new_tokens=16384,wall_seconds_including_startup=elapsed,
          actual_tokens_per_second=sum(lengths)/elapsed,p50=float(np.median(lengths)),p90=float(np.quantile(lengths,.9)),
          note='One AIME24 problem; samples and seeds are reused in the official checkpoint evaluation.'))

if __name__=='__main__':
    step=int(sys.argv[1])
    audit(step)
