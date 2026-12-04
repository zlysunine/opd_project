import fcntl
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from opsd_full20.run_experiment import VLLM,environment
from scripts.research.common import file_hash
from .common import ROOT,OPSD,BASE,OUT,CFG,METHODS,checkpoint,root,setup,read,rows,write,write_rows
from .generate import bind


def logged(module,args,path):
    with path.open('a') as log:
        subprocess.run([sys.executable,'-u','-m',module,*args],env=environment(),cwd=ROOT,check=True,stdout=log,stderr=subprocess.STDOUT)


def generate(method,kind,step):
    generation=bind(method)
    folder=root(method)/'generation'/f'{step:02d}_{kind}'
    folder.mkdir(exist_ok=True,parents=True)
    sha=file_hash(checkpoint(method,step)/'model.safetensors')
    receipt=folder/'complete.json'
    if receipt.exists():
        assert read(receipt)['checkpoint_sha256']==sha
        return
    tic=time.monotonic()
    with ExitStack() as stack:
        workers=[]
        try:
            for rank in range(8):
                log=stack.enter_context((folder/f'gpu_{rank}.log').open('a'))
                env=environment();env['CUDA_VISIBLE_DEVICES']=str(rank)
                workers.append(subprocess.Popen([VLLM,'-u','-m','full20_comparison.generate',method,kind,str(step),str(rank),'8',sha],
                    env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            while any(p.poll() is None for p in workers):
                if any(p.returncode not in (0,None) for p in workers): raise RuntimeError(str(folder))
                time.sleep(2)
            assert all(p.returncode==0 for p in workers),folder
        finally:
            for p in workers:
                if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
            for p in workers:p.wait()
    out=generation.combine(kind,step)
    assert all(r['source_step']==step and r['checkpoint_sha256']==sha for r in out)
    write(receipt,dict(step=step,kind=kind,checkpoint_sha256=sha,requests=len(out),
                      tokens=sum(r['response_length'] for r in out),wall_seconds=time.monotonic()-tic))


def share_base(method):
    from transformers import AutoTokenizer
    from .common import prompt
    from importlib.metadata import version
    gen=bind(method); sha=file_hash(BASE/'model.safetensors')
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    backend=subprocess.check_output([VLLM,'-c','import importlib.metadata as m; print(m.version("vllm"))'],text=True).strip()
    assert backend=='0.13.0'
    receipt={}
    for kind in ['mean12','live','fixed']:
        source=OPSD/'generation'/f'00_{kind}'
        assert read(source/'complete.json')['checkpoint_sha256']==sha
        required=gen.requests_for(kind,0)
        for i,(q,j,seed,temp,top_p,cap) in enumerate(required):
            r=read(source/f'{i:04d}.json')
            assert (r['checkpoint_sha256'],r['source_step'],r['sample'],r['seed'],r['problem_id'],r['temperature'],r['top_p'],r['max_tokens'])==(sha,0,j,seed,q['problem_id'],temp,top_p,cap)
            assert r['prompt_ids']==tok.encode(prompt(q['question']),add_special_tokens=False)
        dst=root(method)/'generation'/f'00_{kind}';dst.parent.mkdir(exist_ok=True)
        if not dst.exists():dst.symlink_to(source)
        assert dst.resolve()==source.resolve()
        gen.combine(kind,0)
        receipt[kind]=dict(requests=len(required),receipt_sha256=file_hash(source/'complete.json'))
    write(root(method)/'base_reuse.json',dict(model_sha256=sha,vllm=backend,transformers=version('transformers'),sources=receipt,
        frozen_manifest_sha256=file_hash(OPSD/'new_probe/probe_manifest.jsonl')))


def budgets(method):
    history=[read(root(method)/f'step_{i:02d}/complete.json') for i in range(1,21)]
    budget=dict(optimized_tokens=0,rollout_tokens=0,teacher_forward_tokens=0,wall_seconds=0.)
    output=[]
    for h in history:
        for k in ('optimized_tokens','rollout_tokens'):budget[k]+=h[k]
        budget['wall_seconds']+=h['update_process_seconds']
        if method=='grpo':budget['wall_seconds']+=read(root(method)/'generation'/f"{h['step']-1:02d}_train/complete.json")['wall_seconds']
        output.append(dict(step=h['step'],budget=dict(budget),metrics={**h['metrics'],'grad_norm':h['grad_norm']}))
    write_rows(root(method)/'train/metrics.jsonl',output)


def run():
    setup()
    for method in METHODS:share_base(method)
    while subprocess.run(['systemctl','--user','is-active','--quiet','full20-comparison-sft.service']).returncode==0:
        time.sleep(10)
    missing=[i for i in range(1,21) if not (root('sft')/f'step_{i:02d}/complete.json').exists()]
    if missing:
        logged('torch.distributed.run',['--standalone','--nproc-per-node=8','--module','full20_comparison.train','sft',str(missing[0]),'20'],OUT/'sft.log')
    for step in range(1,21):
        if not (root('grpo')/f'step_{step:02d}/complete.json').exists():
            generate('grpo','train',step-1)
            logged('torch.distributed.run',['--standalone','--nproc-per-node=8','--module','full20_comparison.train','grpo',str(step),str(step)],root('grpo')/f'update_{step:02d}.log')
        r=read(root('grpo')/f'step_{step:02d}/complete.json')
        print('grpo verified',step,r['metrics'],flush=True)
    for method in METHODS:
        budgets(method)
        for step in CFG['monitor_steps']:
            if step:
                if step in CFG['eval_steps']:generate(method,'mean12',step)
                generate(method,'live',step)
            if not (root(method)/'hidden'/f'layer_anchor_{step:02d}.png').exists():
                logged('full20_comparison.analyze',[method,str(step)],root(method)/f'analysis_{step:02d}.log')
            print('monitor verified',method,step,flush=True)
    from .report import finish
    finish()

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
