"""Recover historical split membership from its complete ID export and pinned native shards."""
import csv
from collections import Counter
import random
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from analysis.prepare_probe import normalized_question
from scripts.research.answer_protocol import answer_metadata, evaluate_answer
from scripts.research.common import digest, file_hash
from .common import ROOT, HERE, BASE, RUN, CFG, prompt, write, write_rows

def prepare():
    membership = next(ROOT.glob('results/20261028*/data/probe_membership.csv'))
    with membership.open(encoding='utf-8-sig') as stream:
        members = list(csv.DictReader(stream))
    split_counts = Counter(r['split'] for r in members)
    assert split_counts == dict(train=2814, validation=512, heldout_probe=50, train_probe=4)
    wanted = {r['problem_id'] for r in members}
    native = {}
    total = 0
    shards = sorted((HERE/'inputs/deepmath').glob('*.parquet'))
    if len(shards) != 10:
        raise ValueError('The 10 verified DeepMath shards are required')
    for file in shards:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=512,columns=['question','final_answer','difficulty','topic','r1_solution_1']):
            for i,r in enumerate(batch.to_pylist(), total):
                key = digest(normalized_question(r['question']))[:20]
                if key in wanted:
                    native.setdefault(key, []).append((i,r))
            total += batch.num_rows
    assert total == 103022 and set(native) == wanted
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    data = {split:[] for split in split_counts}
    duplicates = []
    for m in members:
        key = m['problem_id']
        candidates = []
        for index,r in native[key]:
            if r['difficulty'] != float(m['difficulty']) or not 5 <= r['difficulty'] <= 7:
                continue
            topic_parts = [x.strip() for x in r['topic'].split('->')]
            if topic_parts[min(1,len(topic_parts)-1)] != m['topic']:
                continue
            question, ref = r['question'], r['r1_solution_1']
            gt = str(r['final_answer'])
            if not evaluate_answer(ref, gt, row={'question':question})['correct']:
                continue
            ids = tok.encode(prompt(question), add_special_tokens=False)
            teacher = tok.encode(prompt(question,ref), add_special_tokens=False)
            if len(ids)>2048 or len(teacher)>2048:
                continue
            assert ids == tok.encode(prompt(question,''),add_special_tokens=False)
            candidates.append(dict(problem_id=key,question=question,ground_truth=gt,privilege_text=ref,
                       benchmark='DeepMath-103K',split=m['split'],topic_label=m['topic'],difficulty=r['difficulty'],
                       native_row=index, **answer_metadata({'question':question,'ground_truth':gt})))
        if not candidates:
            raise ValueError(f'Missing verified row {key}')
        if len(candidates)>1:
            duplicates.append({'id':key,'native_rows':[r['native_row'] for r in candidates]})
            # Historical split_rows retains the first eligible row in native order.
            if len({r['ground_truth'] for r in candidates}) != 1:
                raise ValueError(f'Conflicting labels for {key}')
        data[m['split']].append(candidates[0])
    train_ids = {r['problem_id'] for r in data['train']}
    held = {r['problem_id'] for r in data['heldout_probe']}
    val = {r['problem_id'] for r in data['validation']}
    assert not(train_ids & held or train_ids & val or held & val)
    assert {r['problem_id'] for r in data['train_probe']} <= train_ids
    aime = []
    for r in pq.read_table(next((HERE/'inputs/aime24').glob('*.parquet'))).to_pylist():
        ans = re.fullmatch(r'\\boxed\{(\d{1,3})\}',r['solution'])
        assert ans
        aime.append(dict(problem_id=f"aime24-{r['id']}", question=r['problem'],ground_truth=str(int(ans[1])),source_url=r['url'],split='aime24'))
    assert len({r['problem_id'] for r in aime}) == len({r['question'] for r in aime}) == len(aime) == 30
    texts = [normalized_question(r['question']).casefold() for r in data['train']+aime]
    sim = TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform(texts)
    scores = cosine_similarity(sim[-30:],sim[:-30])
    matches = [dict(aime=aime[i]['problem_id'],train=data['train'][j]['problem_id'],similarity=float(scores[i,j]),
                    exact=texts[-30+i]==texts[j]) for i in range(30) for j in range(len(data['train'])) if scores[i,j]>=0.80]
    write(RUN/'leakage.json', {'char_ngram_range':[3,5],'threshold':0.8,'suspects':matches,'max_score':float(scores.max())})
    if any(m['exact'] for m in matches):
        raise ValueError('Exact train/AIME24 overlap, review leakage.json')
    for split,values in {**data,'aime24':aime}.items():
        write_rows(RUN/'data'/f'{split}.jsonl',values)
    order = sorted(train_ids)
    random.Random(CFG['seed']).shuffle(order)
    schedule=[order[i:i+8] for i in range(0,160,8)]
    write(RUN/'schedule.json', schedule)
    write(RUN/'data_identity.json',{'official_revisions':[CFG['dataset_revision'],CFG['aime24_revision']],
          'native_rows':total,'shard_sha256':{p.name:file_hash(p) for p in shards},'membership_sha256':file_hash(membership),
          'counts':dict(split_counts),'aime':30,'unique_exposures':160,'duplicate_matches':duplicates,
          'split_hashes':{p.name:file_hash(p) for p in (RUN/'data').glob('*.jsonl')}})

if __name__=='__main__':
    prepare()
