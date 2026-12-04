import json
import os
from pathlib import Path

from scripts.research.answer_protocol import build_student_prompt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = HERE / 'run'
BASE = HERE / 'inputs/base'
CFG = json.loads((HERE / 'config.json').read_text())

def prompt(question, reference=''):
    return f'Reference information:\n{reference}\n\n' + build_student_prompt(question)

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def checkpoint(step):
    return BASE if step == 0 else RUN / f'step_{step:02d}' / 'policy'
