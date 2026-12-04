"""Build offline, sample-paired readers from the shared mean@12 experiment."""
import csv
import json
import os
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from scripts.research.answer_protocol import INSTRUCTIONS
from .common import BASE, HERE, METHODS, OPSD, OUT, prompt, read, rows

ARMS = ('opsd', *METHODS)
SPLITS = ('heldout_probe', 'aime24')


def select_examples(candidates, arms, pinned=()):
    """Balance methods, prefer new questions, and break ties in seeded order."""
    pool = [key for key in candidates if key[0] in arms]
    random.Random(42).shuffle(pool)
    selected = [key for key in pinned if key in pool]
    by_arm = Counter(key[0] for key in selected)
    by_question = Counter(key[1] for key in selected)
    pool = [key for key in pool if key not in selected]
    while len(selected) < 50:
        key = min(pool, key=lambda k: (by_arm[k[0]], by_question[k[1]]))
        pool.remove(key)
        selected.append(key)
        by_arm[key[0]] += 1
        by_question[key[1]] += 1
    return selected


def build_case_atlases():
    questions = {(r['split'],r['problem_id']): r for split in SPLITS
                 for r in rows(OPSD/'data'/f'{split}.jsonl')}
    tokenizer = Tokenizer.from_file(str(BASE/'tokenizer.json'))
    prompts = {key: prompt(q['question']) for key, q in questions.items()}
    prompt_ids = {key: tokenizer.encode(text, add_special_tokens=False).ids for key, text in prompts.items()}
    directories = {'base': OPSD, 'opsd': OPSD, **{arm: OUT/arm for arm in METHODS}}
    indices = {}
    correct_counts = Counter()
    with (OPSD/'evaluation/all_samples.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['step'] == '0':
                key = (r['split'], r['problem_id'], int(r['sample']), r['seed'])
                indices[key] = Path(r['raw']).name

    scores = defaultdict(dict)
    with (OUT/'all_scores.csv').open() as stream:
        for r in csv.DictReader(stream):
            if r['step'] not in ('0', '20'):
                continue
            key = (r['split'], r['problem_id'], int(r['sample']), r['seed'])
            arm = 'base' if r['step'] == '0' else r['method']
            if arm == 'base' and r['method'] != 'opsd':
                continue
            assert key in indices and key not in scores[arm]
            scores[arm][key] = r
            correct_counts[arm, key[:2]] += r['correct'] == 'True'
    assert len(indices) == 960 and all(scores[arm].keys() == indices.keys() for arm in directories)

    @lru_cache(None)
    def response(arm, key):
        step = 0 if arm == 'base' else 20
        path = directories[arm]/'generation'/f'{step:02d}_mean12'/indices[key]
        raw = read(path)
        score = scores[arm][key]
        assert (raw['split'], raw['problem_id'], raw['sample'], str(raw['seed'])) == key
        if raw['prompt_ids'] != prompt_ids[key[:2]]:
            raise ValueError(f'Archived input differs from the evaluation prompt: {path}')
        assert raw['source_step'] == step and raw['ground_truth'] == questions[key[:2]]['ground_truth']
        assert all(str(raw[k]) == score[k] for k in ('correct','response_length','extraction_failed','truncated'))
        assert (raw['extracted_answer'] or '') == score['extracted_answer']
        tokens = raw['response_ids']
        assert len(tokens) == raw['response_length']
        grams = len(tokens) - 3
        repeat = 1 - len(set(zip(tokens,tokens[1:],tokens[2:],tokens[3:])))/grams if grams > 0 else None
        return dict(text=raw['response_text'], length=len(tokens), repeat=repeat,
                    answer=raw['extracted_answer'], correct=raw['correct'], truncated=raw['truncated'],
                    parse=raw['parse_status'], finish=raw['finish_reason'], count=correct_counts[arm,key[:2]],
                    path=os.path.relpath(path, HERE))

    template = (HERE/'case_reader.html').read_text()
    for improved, name, title in ((False, 'regression', 'Base 答对 → 训练后答错'),
                                  (True, 'improvement', 'Base 答错 → 训练后答对')):
        candidates = [(arm, key[:2], key) for arm in ARMS for key in sorted(indices)
                      if (scores[arm][key]['correct'] == 'True') == improved
                      and scores['base'][key]['correct'] != scores[arm][key]['correct']]
        # Keep the two previously inspected OPSD responses accessible in the regression reader.
        pinned = [] if improved else [k for k in candidates if k[0]=='opsd' and indices[k[2]] in ('0783.json','0813.json')]
        groups = {'mixed': select_examples(candidates, ARMS, pinned)}
        groups.update({arm: select_examples(candidates, (arm,), pinned) for arm in ARMS})
        teacher_prompts = {}
        records = []
        indices_in_reader = {}
        views = {}
        for label, group in groups.items():
            views[label] = []
            for case in group:
                arm, (split, qid), key = case
                if case not in indices_in_reader:
                    q = questions[split, qid]
                    if arm == 'opsd' and split == 'heldout_probe':
                        reference = q['privilege_text']
                        if not reference.strip():
                            raise ValueError(f'Missing DeepMath reference for {qid}')
                        teacher_prompts[qid] = prompt(q['question'], reference)
                    indices_in_reader[case] = len(records)
                    records.append(dict(method=arm, split=split, id=qid, question=q['question'], truth=q['ground_truth'],
                                        prompt=prompts[split,qid],
                                        sample=key[2], seed=key[3], base=response('base',key), after=response(arm,key)))
                views[label].append(indices_in_reader[case])
        data = dict(records=records, views=views, teacher_prompts=teacher_prompts,
                    teacher_template=prompt('{question}', '{r1_solution_1}'), pool=Counter(k[0] for k in candidates),
                    prompt_template=prompt('{question}'), instructions=INSTRUCTIONS)
        encoded = json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
        target = HERE/f'{name}_cases.html'
        pinned_note = '退化视图保留了此前核查的两个 OPSD 案例（0783、0813）。' if pinned else ''
        html = template.replace('__TITLE__',title).replace('__PINNED__',pinned_note).replace('__DATA__',encoded)
        tmp = target.with_suffix('.html.partial')
        tmp.write_text(html)
        tmp.replace(target)
