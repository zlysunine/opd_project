"""Cross-check recorded training and evaluation data against the pinned inputs."""
from collections import Counter
import csv
import json
from .common import BASE, CFG, RUN, prompt, rows, write
from .generation import grade_answer, requests_for


def read(path):
    return json.loads(path.read_text())


def check_prompts():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    sources = {}
    for split in ('train', 'validation', 'heldout_probe', 'train_probe', 'aime24'):
        sources.update({r['problem_id']:r for r in rows(RUN/'data'/f'{split}.jsonl')})
    student_ids = {}
    lengths = []
    for key, row in sources.items():
        ids = tokenizer.encode(prompt(row['question']), add_special_tokens=False)
        empty_teacher = tokenizer(prompt(row['question'], ''), add_special_tokens=False).input_ids
        if ids != empty_teacher:
            raise ValueError(f'Empty teacher differs from the student at {key}')
        student_ids[key] = ids
        if 'privilege_text' in row:
            conditioned = tokenizer.encode(prompt(row['question'], row['privilege_text']), add_special_tokens=False)
            assert conditioned != ids and len(conditioned) <= CFG['max_teacher_prompt_length']
            lengths.append(len(conditioned))
    summary = dict(unique_questions=len(sources), identical_empty_reference=len(sources),
                   nonempty_deepmath_references=len(lengths), max_teacher_prompt_tokens=max(lengths),
                   tokenizer_class=type(tokenizer).__name__, add_special_tokens=False)
    write(RUN/'prompt_identity.json', summary)
    return student_ids


def training_audit(student_ids):
    from scripts.research.common import file_hash
    schedule = read(RUN/'schedule.json')
    previous = file_hash(BASE/'model.safetensors')
    tokens = 0
    teacher_tokens = 0
    steps = []
    lengths_by_step = []
    for step, question_ids in enumerate(schedule, start=1):
        d = RUN/f'step_{step:02d}'
        receipt = read(d/'complete.json')
        expected = requests_for('train', step-1)
        generated = rows(d/'rollouts.jsonl')
        assert len(expected) == len(generated) == 64
        assert len(set(question_ids)) == 8
        assert len(list(d.glob('rank*.pt'))) == 8
        assert receipt['unique_question_ids'] == question_ids
        assert receipt['source_sha256'] == previous and receipt['optimizer_updates'] == step
        assert receipt['changed_fp32_elements'] > 0 and receipt['trainable_parameters'] == receipt['total_parameters']
        for row, (q, sample, seed, *_) in zip(generated, expected, strict=True):
            key = q['problem_id']
            assert row['checkpoint_sha256'] == previous and row['problem_id'] == key
            assert row['sample'] == sample and row['seed'] == seed and row['prompt_ids'] == student_ids[key]
            assert 0 < len(row['response_ids']) == row['response_length'] <= CFG['max_response_length']
        assert receipt['optimized_tokens'] == sum(r['response_length'] for r in generated)
        assert file_hash(d/'policy/model.safetensors') == receipt['policy_sha256']
        previous = receipt['policy_sha256']
        tokens += receipt['optimized_tokens']
        teacher_tokens += receipt['teacher_forward_tokens']
        steps.append(receipt)
        lengths=sorted(r['response_length'] for r in generated)
        lengths_by_step.append(dict(step=step, total_tokens=sum(lengths), min_tokens=lengths[0],
                                    max_tokens=lengths[-1], avg_tokens=sum(lengths)/len(lengths),
                                    truncated=sum(r['truncated'] for r in generated),
                                    fraction_truncated=sum(r['truncated'] for r in generated)/len(lengths)))
    with (RUN/'train/rollout_lengths.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(lengths_by_step[0]))
        writer.writeheader()
        writer.writerows(lengths_by_step)
    return dict(updates=len(steps), exposures=len({key for group in schedule for key in group}),
                rollout_samples=sum(r['rollouts'] for r in steps), tokens=tokens, teacher_tokens=teacher_tokens,
                max_training_reserved_mib=max(rank['peak_reserved_mib'] for r in steps for rank in r['rank_measurements']))


def evaluation_audit(student_ids):
    records = []
    for step in CFG['eval_steps']:
        expected = requests_for('mean12',step)
        root = RUN/'generation'/f'{step:02d}_mean12'
        receipt = read(root/'complete.json')
        assert receipt['requests'] == len(expected) == 960
        totals = Counter()
        correct = Counter()
        for index,(q, sample, seed, temp, top_p, cap) in enumerate(expected):
            value = read(root/f'{index:04d}.json')
            key, split = q['problem_id'], q['split']
            assert (value['problem_id'], value['split'], value['sample'], value['seed']) == (key, split, sample, seed)
            assert value['source_step'] == step and value['checkpoint_sha256'] == receipt['checkpoint_sha256']
            assert value['prompt_ids'] == student_ids[key] and value['ground_truth'] == q['ground_truth']
            assert (value['temperature'],value['top_p'],value['max_tokens']) == (temp,top_p,cap)
            assert len(value['response_ids']) == value['response_length']
            verdict = grade_answer(value['response_text'], q, value['truncated'])
            assert value['correct'] == verdict['correct'] and value['extracted_answer'] == verdict['extracted_answer']
            totals[split,key] += 1
            correct[split,key] += int(value['correct'])
            records.append(dict(step=step, split=split, problem_id=key, sample=sample, seed=seed,
                                response_length=value['response_length'], extracted_answer=value['extracted_answer'],
                                ground_truth=q['ground_truth'], correct=value['correct'], truncated=value['truncated'],
                                extraction_failed=value['extraction_failed'], valid_integer=value.get('valid_integer'),
                                finish_reason=value['finish_reason'], raw=str((root/f'{index:04d}.json').relative_to(RUN))))
        for split in ('aime24','heldout_probe'):
            counts = {key:correct[s,key] for s,key in totals if s==split}
            aggregate = read(RUN/'evaluation'/f'{step:02d}_{split}.json')
            assert aggregate['correct_out_of_12_by_question'] == counts and all(n==12 for n in totals.values())
            assert aggregate['samples'] == 12*len(counts) and aggregate['mean_at_12'] == sum(counts.values())/(12*len(counts))
    with (RUN/'evaluation/all_samples.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (RUN/'evaluation/incorrect_samples.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(r for r in records if not r['correct'])
    return len(records)


def audit():
    ids = check_prompts()
    train = training_audit(ids)
    samples = evaluation_audit(ids)
    write(RUN/'independent_audit.json', dict(training=train, independently_regraded=samples, prompt_identity=read(RUN/'prompt_identity.json')))


if __name__ == '__main__':
    audit()
