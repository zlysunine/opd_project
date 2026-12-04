"""Resume only completed units; stop immediately if any required stage fails."""
from contextlib import ExitStack
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import numpy as np
from scripts.research.common import file_hash,checkpoint_identity
from .common import HERE, ROOT, RUN, BASE, CFG, checkpoint, write
from .generation import combine

VLLM = os.environ.get('OPSD_VLLM_PYTHON','/home/star/miniconda3/envs/vllm_serve/bin/python')

def environment():
    return {**os.environ,'PYTHONPATH':os.pathsep.join([str(ROOT),str(HERE/'inputs/deps'),os.environ.get('PYTHONPATH','')]),
            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
            'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','NCCL_P2P_DISABLE':'1',
            'VLLM_CACHE_ROOT':str(HERE/'inputs/vllm_cache'),'NCCL_IB_DISABLE':'1','VLLM_WORKER_MULTIPROC_METHOD':'spawn','VLLM_NO_USAGE_STATS':'1'}

def logrun(command,name,env=None):
    with (RUN/f'{name}.log').open('a') as f:
        subprocess.run(command,env=env or environment(),cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)

def generate(kind,step):
    root=RUN/'generation'/f'{step:02d}_{kind}'
    root.mkdir(exist_ok=True,parents=True)
    sha=file_hash(checkpoint(step)/'model.safetensors')
    receipt=root/'complete.json'
    if receipt.exists():
        assert json.loads(receipt.read_text())['checkpoint_sha256']==sha
        combine(kind,step)
        return
    replicas=8
    start=time.monotonic()
    with ExitStack() as stack:
        procs=[]
        try:
            for rank in range(replicas):
                env=environment()
                env['CUDA_VISIBLE_DEVICES']=str(rank)
                log=stack.enter_context((root/f'gpu_{rank}.log').open('a'))
                procs.append(subprocess.Popen([VLLM,'-u','-m','opsd_full20.generation',kind,str(step),str(rank),str(replicas),sha],env=env,
                             cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
            while any(p.poll() is None for p in procs):
                if any(p.returncode not in (0,None) for p in procs):
                    raise RuntimeError(f'generation failed: {root}')
                time.sleep(2)
            if any(p.returncode for p in procs):raise RuntimeError(f'generation failed: {root}')
        finally:
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
            for p in procs:p.wait()
    outputs=combine(kind,step)
    elapsed=time.monotonic()-start
    lengths=[o['response_length'] for o in outputs]
    write(receipt,dict(checkpoint_sha256=sha,kind=kind,step=step,requests=len(outputs),wall_seconds=elapsed,tokens=sum(lengths),
          tokens_per_second=sum(lengths)/elapsed,p50=float(np.median(lengths)),p90=float(np.quantile(lengths,.90))))

def run():
    base_id=checkpoint_identity(BASE)
    if base_id!='ba288b1460aa43317f35b35e1e61cfb7f975ceaabb439c1b6d455d7bef4644ee':
        raise ValueError(f'Base content identity mismatch: {base_id}')
    assert len(json.loads((RUN/'schedule.json').read_text()))==20
    for step in range(1,21):
        folder=RUN/f'step_{step:02d}'
        generate('train',step-1)
        if not (folder/'complete.json').exists():
            logrun([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=8','--module',
                    'opsd_full20.train_step',str(step)],f'update_{step:02d}')
        result=json.loads((folder/'complete.json').read_text())
        assert result['optimizer_updates']==step and result['changed_fp32_elements']>0
        if step in (1,3,5,10,20) and not (folder/'drift.json').exists():
            logrun([sys.executable,'-m','opsd_full20.drift',str(step)],f'drift_{step:02d}')
        print('optimizer_step_verified',step,result['forward_kl'],result['optimized_tokens'],flush=True)
        if step==5:
            times=[json.loads((RUN/f'step_{i:02d}'/'complete.json').read_text())['update_process_seconds']+
                   json.loads((RUN/'generation'/f'{i-1:02d}_train/complete.json').read_text())['wall_seconds'] for i in (3,4,5)]
            write(RUN/'estimate_after_step5.json',{'steps':[3,4,5],'seconds':times,'remaining_training_seconds':15*float(np.median(times))})
            if not (RUN/'aime24_speed_sample.json').exists():
                from .drift import eval_speed_sample
                eval_speed_sample()
    generate('fixed',0)
    for step in CFG['monitor_steps']:
        if step in CFG['eval_steps']:generate('mean12',step)
        generate('live',step)
        if not (RUN/'hidden'/f'layer_anchor_{step:02d}.png').exists():
            logrun([sys.executable,'-m','opsd_full20.analysis_run',str(step)],f'analysis_{step:02d}')
        print('monitor_verified',step,flush=True)
    from .report import report
    report()

if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    with (RUN/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
