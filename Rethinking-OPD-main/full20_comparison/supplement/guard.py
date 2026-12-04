"""CPU supervisor. Foreign compute contexts are never sent signals."""
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .queue import MODULE, OUT, PYTHON, ROOT, UNIT, VLLM, environment, read, receipt, tasks, write

INTERVAL = 60
IDLE_SECONDS = 600
BOOT = Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def smi(fields, group):
    result = subprocess.check_output(['nvidia-smi',f'--query-{group}={fields}',
                                     '--format=csv,noheader,nounits'], text=True, timeout=12)
    return [[part.strip() for part in line.split(',')] for line in result.splitlines() if line.strip()]


def proc(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(') ',1)[1].split()
    except (FileNotFoundError,ProcessLookupError):
        return None
    # Linux can mask exit_code for other UIDs. Never interpret a masked zero as success.
    try:
        readable_status=Path(f'/proc/{pid}').stat().st_uid==os.getuid() and os.access(f'/proc/{pid}/mem',os.R_OK)
    except FileNotFoundError:
        return None
    return dict(pid=pid,start=int(fields[19]),parent=int(fields[1]),state=fields[0],
                exit_code=int(fields[49]) if readable_status and len(fields)>49 else None)


def matching_process(record):
    current=proc(record['pid'])
    return current if current and current['start']==record['start'] else None


def cgroup(pid):
    try:
        return Path(f'/proc/{pid}/cgroup').read_text().splitlines()[0].split(':',2)[2].split('/')
    except (IndexError,FileNotFoundError,PermissionError,ProcessLookupError):
        return []


def snapshot():
    devices={u:dict(index=int(i),memory=int(m),util=int(v),pids=[]) for i,u,m,v in
             smi('index,uuid,memory.used,utilization.gpu','gpu')}
    if not devices:
        raise RuntimeError('No GPU telemetry')
    for u,p in smi('gpu_uuid,pid','compute-apps'):
        devices[u]['pids'].append(int(p))
    return devices


def occupied(state, pid, known):
    ident=proc(pid)
    key=f"{pid}:{ident['start'] if ident else 'unknown'}"
    if key in state['jobs']:
        return False
    if state['released']:
        state['jobs'].clear()
    leader=None
    if ident:
        for rule in known:
            cur=ident
            while cur:
                if (cur['pid'],cur['start'])==(rule['pid'],rule['start']):
                    leader=rule
                    break
                cur=proc(cur['parent']) if cur['parent']>1 else None
            if leader:
                break
    state['jobs'][key]={'worker':ident,'leader':leader}
    state['released']=False
    state['epoch']=time.time_ns()
    return True


def finished(job):
    leader=job['leader']
    if not leader or (job['worker'] and matching_process(job['worker'])):
        return False
    cur=matching_process(leader)
    if cur:
        return cur['state']=='Z' and cur['exit_code']==0
    path=leader.get('final_checkpoint')
    if path and Path(path).is_file():
        return read(Path(path)).get('step')==leader['final_step']
    return bool(leader.get('success_observed'))


def release_confirmed(board, uuid):
    explicit=OUT/'releases'/f'{uuid}.json'
    if explicit.exists():
        proof=read(explicit)
        if proof.get('boot')==BOOT and proof.get('epoch')==board['epoch'] and proof.get('released') is True:
            return True
    return bool(board['jobs']) and all(finished(job) for job in board['jobs'].values())


def start(job, uuid):
    unit='opsd-val-'+job+'-'+str(os.getpid())+'-'+str(time.monotonic_ns())+'.service'
    python=VLLM if job.split('-')[0] in ('student','teacher','greedy') else PYTHON
    cmd=['systemd-run','--user','--quiet','--wait','--collect','--unit='+unit,
         '--property=BindsTo='+UNIT,'--property=After='+UNIT,'--property=KillMode=control-group',
         '--property=TimeoutStopSec=20s','--working-directory='+str(ROOT)]
    env=dict(environment(),CUDA_VISIBLE_DEVICES=uuid or '',PYTHONUNBUFFERED='1')
    env['PATH']=os.pathsep.join([str(Path(python).parent),'/usr/local/cuda/bin',os.environ.get('PATH',os.defpath)])
    cmd += ['--setenv='+key+'='+value for key,value in env.items()]
    cmd += [python,'-B','-m',MODULE+'.work',job]
    handle=subprocess.Popen(cmd)
    return dict(job=job,unit=unit,handle=handle,gpu=uuid,stopping=False)


def stop(item):
    if not item['stopping']:
        subprocess.run(['systemctl','--user','stop','--no-block',item['unit']],check=True,timeout=8)
        item['stopping']=True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'guard.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    history=OUT/'occupations.json'
    saved=read(history) if history.is_file() else {}
    boards=saved.get('boards',{}) if saved.get('boot')==BOOT else {}
    known=read(OUT/'launchers.json')
    known=known['jobs'] if known['boot']==BOOT else []
    idle={};active={};failures={};retry={}; sequence=list(tasks())
    last_check=time.monotonic()
    while True:
        if time.monotonic()-last_check>INTERVAL+15:
            idle.clear()
        last_check=time.monotonic()
        status=dict(time=now(),service=UNIT,boot=BOOT,armed=(OUT/'ready.json').is_file())
        try:
            for job,item in list(active.items()):
                rc=item['handle'].poll()
                if rc is None:continue
                if rc or not receipt(job).exists():
                    if not item['stopping']:
                        failures[job]=failures.get(job,0)+1
                        retry[job]=time.monotonic()+min(3600,60*2**min(6,failures[job]))
                        print(now(),'worker failed',job,item['unit'],rc,flush=True)
                del active[job]
            devices=snapshot()
            # Observe terminal status on the identified launcher when visible.
            for b in boards.values():
                for observed in b['jobs'].values():
                    leader=observed['leader']
                    if leader:
                        p=matching_process(leader)
                        if p and p['state']=='Z' and p['exit_code']==0:leader['success_observed']=True
            for uuid,device in devices.items():
                board=boards.setdefault(uuid,dict(jobs={},released=False,epoch=time.time_ns()))
                own=next((item for item in active.values() if item['gpu']==uuid),None)
                foreign=[pid for pid in device['pids'] if not own or own['unit'] not in cgroup(pid)]
                if foreign:
                    idle.pop(uuid,None)
                    for pid in foreign:occupied(board,pid,known)
                    if own:stop(own)
                    device['state']='occupied'
                elif own:
                    device['state']='running' if not own['stopping'] else 'yielding'
                elif device['util']!=0 or device['memory']>128:
                    idle.pop(uuid,None);device['state']='not_idle'
                elif not board['released'] and not release_confirmed(board,uuid):
                    idle.pop(uuid,None);device['state']='waiting_for_job_completion_evidence'
                else:
                    board['released']=True
                    idle.setdefault(uuid,time.monotonic())
                    device['idle_seconds']=int(time.monotonic()-idle[uuid])
                    device['state']='available' if device['idle_seconds']>=IDLE_SECONDS else 'observing_idle'
            write(history,dict(boot=BOOT,boards=boards))
            pending=[job for stage,job in sequence if not receipt(job).is_file()]
            status.update(devices=devices,total=len(sequence),completed=len(sequence)-len(pending),next=pending[:1])
            if not pending:
                status['state']='complete';write(OUT/'status.json',status);return
            # CPU publishers are barriers. No later stage starts ahead of them.
            batch=[]
            for job in pending:
                if job.startswith('publish-'):
                    if not batch:batch=[job]
                    break
                batch.append(job)
            available=[j for j in batch if j not in active and retry.get(j,0)<=time.monotonic()]
            if not (OUT/'ready.json').is_file():available=[]
            if available and available[0].startswith('publish-'):
                job=available.pop(0);active[job]=start(job,None)
            for uuid,device in devices.items():
                if not available or device['state']!='available':continue
                check=snapshot().get(uuid)
                if not check or check['pids'] or check['util'] or check['memory']>128:
                    for pid in (check or {}).get('pids',[]):
                        occupied(boards[uuid],pid,known)
                    write(history,dict(boot=BOOT,boards=boards))
                    idle.pop(uuid,None)
                    continue
                job=available.pop(0);active[job]=start(job,uuid)
            status['state']='running' if active else 'waiting'
            status['failures']=failures
        except Exception as exc:
            idle.clear()
            for item in active.values():
                if item['gpu']:stop(item)
            status.update(state='waiting_telemetry_or_supervisor_error',error=repr(exc))
            print(now(),repr(exc),flush=True)
        status['workers']=[{k:v for k,v in a.items() if k!='handle'} for a in active.values()]
        write(OUT/'status.json',status)
        time.sleep(5 if active else INTERVAL)


if __name__=='__main__':
    main()
