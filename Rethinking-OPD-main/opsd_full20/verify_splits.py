"""Reconstruct historical serialized split rows independently and check archived hashes."""
import json,tempfile
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from scripts.research.data import canonical,prepare_deepmath
from scripts.research.answer_protocol import answer_metadata,build_student_prompt
from scripts.research.common import file_hash,write_jsonl
from .common import HERE,ROOT,RUN,CFG,BASE,rows,write

def verify():
    splits={s:rows(RUN/'data'/f'{s}.jsonl') for s in ('train','validation','heldout_probe','train_probe')}
    wanted={r['native_row'] for values in splits.values() for r in values}
    idx=0
    records={}
    for shard in sorted((HERE/'inputs/deepmath').glob('*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=128):
            for i,raw in enumerate(batch.to_pylist(),idx):
                if i in wanted:
                    r=canonical(raw,i)
                    orig=r['problem_id']
                    records[i]={**r,'source_problem_id':orig,'problem_id':f'{orig}__row{i}'}
            idx+=batch.num_rows
    archived=json.loads(next(ROOT.glob('results/20261028*/provenance/shared/probe/complete.json')).read_text())['files']
    with tempfile.TemporaryDirectory(dir=RUN) as temp:
        root=Path(temp)
        order=sorted(wanted)
        payload=prepare_deepmath([records[i] for i in order],root/'eligible.jsonl',CFG['dataset_revision'],tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True))
        lookup=dict(zip(order,payload))
        result={}
        for split,values in splits.items():
            output=[]
            for new in values:
                r=lookup[new['native_row']]
                r={**r,**answer_metadata(r),'reference_correctness':True}
                r={**r,'original_id':r['problem_id'],'problem_id':new['problem_id'],'topic_label':new['topic_label'],
                   'topic_label_level':min(2,len(r['topic'].split('->'))),'messages':[{'role':'user','content':build_student_prompt(r['question'])}],'split':split}
                output.append(r)
            name=split+'.jsonl'
            write_jsonl(root/name,output)
            result[split]=dict(archive=archived[name],reconstruction=file_hash(root/name))
        write(RUN/'historical_split_verification.json',result)
        verified={k:v['archive']==v['reconstruction'] for k,v in result.items()}
        print(verified)
        if not all(verified.values()):raise ValueError('Historical split bytes differ')
if __name__=='__main__':verify()
