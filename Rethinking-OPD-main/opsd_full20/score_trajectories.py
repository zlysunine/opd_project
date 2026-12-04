"""Score disjoint fixed/live trajectories with the original full-vocabulary diagnostic."""
from contextlib import ExitStack
import json
import os
import subprocess
import sys
from .common import BASE, CFG, ROOT, RUN, checkpoint, rows, write, write_rows
from scripts.research.common import digest, file_hash


def score_key(row):
    return (row['pool'], row['problem_id'])


def score(step, rank, directory):
    from .analysis_run import FullModel, historical_config
    from analysis.trajectory_distributions import trajectory_metrics
    from pathlib import Path
    root = Path(directory)
    current = FullModel(checkpoint(step), str(step), device='cuda', dtype='bfloat16', prompt_mode='plain_completion')
    initial = current if step == 0 else FullModel(BASE, CFG['model_revision'], device='cuda', dtype='bfloat16', prompt_mode='plain_completion')
    monitor = historical_config()['monitor']
    tasks = rows(root/f'input_{rank}.jsonl')
    results = []
    for row in tasks:
        assert current.prompt(row) == row['prompt_ids']
        value = trajectory_metrics(current, row, monitor, initial)
        assert value['n_valid_tokens'] == len(row['response_ids'])
        results.append(dict(key=score_key(row), values=value))
    write_rows(root/f'scores_{rank}.jsonl', results)
    write(root/f'complete_{rank}.json', dict(current=current.identity['content_hash'], initial=initial.identity['content_hash'],
          input_hash=file_hash(root/f'input_{rank}.jsonl'), output_hash=file_hash(root/f'scores_{rank}.jsonl')))


def parallel_scores(step, model, monitor_config, records):
    from analysis.common import source_hashes
    from pathlib import Path
    from math import isclose
    from analysis.trajectory_distributions import trajectory_metrics
    initial_id = json.loads((RUN/'new_probe/complete.json').read_text())['identity']['checkpoint_hash']
    identity = digest([model.identity['content_hash'], initial_id, monitor_config, source_hashes(),
                       file_hash(Path(__file__)), [(score_key(r), r['prompt_ids'], r['privilege_text'], r['response_ids']) for r in records]])
    root = RUN/'analysis/trajectory_scores'/f'step_{step:02d}'/identity
    root.mkdir(parents=True, exist_ok=True)
    # The primary process holds its model on GPU 0. Assign one independent
    # historical scorer to each remaining GPU; all reductions stay per question.
    count = CFG['gpus']-1
    partitions = [[] for _ in range(count)]
    loads = [0]*count
    for row in sorted(records, key=lambda r:-len(r['response_ids'])):
        rank = min(range(count), key=loads.__getitem__)
        partitions[rank].append(row)
        loads[rank] += len(row['response_ids']) + 512
    with ExitStack() as files:
        running = []
        try:
            for rank, group in enumerate(partitions):
                write_rows(root/f'input_{rank}.jsonl', group)
                receipt = root/f'complete_{rank}.json'
                if receipt.is_file():
                    continue
                logfile = files.enter_context((root/f'gpu_{rank+1}.log').open('a'))
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES':str(rank+1)}
                running.append(subprocess.Popen([sys.executable, '-m', 'opsd_full20.score_trajectories',str(step),str(rank),str(root)],
                               cwd=ROOT, env=env, stdout=logfile, stderr=subprocess.STDOUT))
            for process in running:
                if process.wait():
                    raise RuntimeError(f'Trajectory scoring failed. See {root}')
        finally:
            for process in running:
                if process.poll() is None:
                    process.terminate()
            for process in running:
                process.wait()
    result = {}
    for rank in range(count):
        receipt = json.loads((root/f'complete_{rank}.json').read_text())
        assert receipt['current'] == model.identity['content_hash'] and receipt['initial'] == initial_id
        assert receipt['input_hash'] == file_hash(root/f'input_{rank}.jsonl')
        assert receipt['output_hash'] == file_hash(root/f'scores_{rank}.jsonl')
        for item in rows(root/f'scores_{rank}.jsonl'):
            key=tuple(item['key'])
            assert key not in result
            result[key] = item['values']
    assert set(result) == {score_key(row) for row in records}
    # Cross-check the complete original input and a direct repeat of one real
    # trajectory on GPU 0 when legacy.extract supplies the initial adapter.
    expected = {score_key(r):(r['prompt_ids'],r['privilege_text'],r['response_ids']) for r in records}
    verified = False
    def lookup(adapter, row, monitor, initial):
        nonlocal verified
        assert adapter is model and monitor == monitor_config['monitor'] and initial.identity['content_hash'] == initial_id
        key=score_key(row)
        assert (row['prompt_ids'],row['privilege_text'],row['response_ids']) == expected[key]
        value = result[key]
        if not verified:
            repeat = trajectory_metrics(adapter, row, monitor, initial)
            assert repeat['metric_token_counts'] == value['metric_token_counts']
            assert all(isclose(v, value['metric_sums'][k], rel_tol=1e-6, abs_tol=1e-6) for k,v in repeat['metric_sums'].items())
            write(root/'gpu0_repeat.json',dict(key=key,n_valid_tokens=repeat['n_valid_tokens'],verified_metric_sums=len(repeat['metric_sums'])))
            verified = True
        return value
    return lookup


if __name__ == '__main__':
    score(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
