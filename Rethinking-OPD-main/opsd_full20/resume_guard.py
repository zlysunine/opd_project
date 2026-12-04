"""Stand by outside the IDE session and resume only after the active runner exits."""
import fcntl
import os
from pathlib import Path
import time

from .common import RUN
from .run_experiment import run


def active_workers():
    roles = {'opsd_full20.generation', 'opsd_full20.analysis_run', 'opsd_full20.score_trajectories',
             'opsd_full20.drift', 'opsd_full20.train_step'}
    matches = []
    for folder in Path('/proc').glob('[0-9]*'):
        try:
            if folder.stat().st_uid != os.getuid():
                continue
            args = (folder/'cmdline').read_bytes().decode(errors='replace').split('\x00')
            if roles.intersection(args) and (folder/'cwd').resolve() == RUN.parent.parent:
                matches.append(int(folder.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return matches


def guard():
    with (RUN/'experiment.lock').open('a') as lock:
        print('Waiting for the active experiment lock', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RUN/'verification.json').is_file():
            print('Verified experiment already complete', flush=True)
            return
        workers = active_workers()
        while workers:
            print('Waiting for remaining experiment workers', workers, flush=True)
            time.sleep(15)
            workers = active_workers()
        print('Resuming verified checkpoints and saved samples', flush=True)
        run()


if __name__ == '__main__':
    guard()
