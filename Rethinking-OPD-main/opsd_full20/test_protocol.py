import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from transformers import AutoTokenizer
from .analysis_run import distances
from .generation import grade_answer
from .common import BASE, prompt

class ProtocolTests(unittest.TestCase):
    def test_empty_teacher_ids(self):
        t=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
        for question in ['An integer n satisfies n² = 4.', '题干\n Reference information:\n{x}']:
            student=t(prompt(question),add_special_tokens=False).input_ids
            self.assertEqual(student,t.encode(prompt(question,''),add_special_tokens=False))
            self.assertNotEqual(student,t.encode(prompt(question,'secret'),add_special_tokens=False))
            self.assertNotIn('secret',prompt(question))
    def test_distances(self):
        pool=np.array([[1.,2.],[4.,0.]],dtype=np.float16)
        base=pool[0]
        sigma=np.sqrt(np.mean((pool.astype(float)-pool.astype(float).mean(axis=0))**2))
        same=distances(base,base,sigma,1e-8)
        self.assertLess(same['hidden_cosine_distance_to_base'],1e-7)
        self.assertEqual(same['hidden_nrmse_to_base'],0)
        doubled=distances(base,2*base,sigma,1e-8)
        self.assertAlmostEqual(doubled['hidden_relative_l2_to_base'],1)
        self.assertLess(doubled['hidden_cosine_distance_to_base'],1e-7)
        self.assertAlmostEqual(doubled['hidden_nrmse_to_base'],np.sqrt(2.5)/(sigma+1e-8))
        self.assertIsNone(distances(base*0,base,sigma,1e-8)['hidden_cosine_distance_to_base'])
    def test_hidden_rows_align_by_id_and_mark_missing_anchors(self):
        from .analysis_run import hidden
        from .common import write,write_rows,rows
        from analysis.common import step_dir
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            c={'output_root':str(root/'analysis'),'probe_root':str(root/'probe')}
            write_rows(root/'probe/fixed_pool.jsonl',[dict(problem_id=k,split='heldout_probe') for k in ['a','b']])
            for step in (0,1):
                directory=step_dir(c,step)
                meta,mats={},{}
                for layer in range(1,29):
                    key=f'student__fixed_base_rollout__heldout_probe__prompt_last__layer{layer}'
                    ids=['a','b'] if not step else ['b','a']
                    meta[key]=dict(sample_ids=ids,position_indices=[{'a':4,'b':7}[k] for k in ids])
                    mats[key]=np.asarray([{'a':[1.,2.],'b':[4.,0.]}[k] for k in ids],dtype=np.float16)*(step+1)
                write(directory/'anchors.json',meta)
                np.savez(directory/'anchors.npz',**mats)
            with patch('opsd_full20.analysis_run.RUN',root):
                hidden(c,0)
                hidden(c,1)
                first=(root/'hidden/step_01.jsonl').read_bytes()
                hidden(c,1)
                self.assertEqual(first,(root/'hidden/step_01.jsonl').read_bytes())
            measured=rows(root/'hidden/step_01.jsonl')
            self.assertEqual(len(measured),2*28*3)
            for row in measured:
                if row['anchor']=='prompt_last':
                    self.assertAlmostEqual(row['hidden_relative_l2_to_base'],1)
                    self.assertEqual(row['base_scale_n'],2)
                else:
                    self.assertEqual(row['status'],'missing_anchor')
                    self.assertIsNone(row['hidden_nrmse_to_base'])

    def test_aime_strict(self):
        q={'split':'aime24','ground_truth':'7'}
        self.assertTrue(grade_answer(r'Final answer: \boxed{007}',q,False)['correct'])
        for s in ['7',r'Final answer: \boxed{7.5}',r'Final answer: \boxed{-7}',r'Final answer: \boxed{7/1}']:
            self.assertFalse(grade_answer(s,q,False)['correct'])
        self.assertFalse(grade_answer(r'\boxed{7}',q,True)['correct'])
