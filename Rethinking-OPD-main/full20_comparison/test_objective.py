"""Numerical checks for the two approved full-batch objectives."""
import unittest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config,Qwen3ForCausalLM
from .train import Objective


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        config=Qwen3Config(vocab_size=41,hidden_size=32,intermediate_size=48,num_hidden_layers=1,
                           num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True,attention_dropout=0.)
        self.model=Qwen3ForCausalLM(config)
        self.sequences=[(torch.tensor([7,8,2]),torch.tensor([3,4,5,6])),(torch.tensor([4,3]),torch.tensor([6,7]))]

    def compare(self,method):
        objective=Objective(self.model,method)
        numerator=0.
        reference=0.
        for i,(p,y) in enumerate(self.sequences):
            advantage=torch.tensor((-1.)**i)
            loss,_=objective(p,y,advantage);numerator+=loss
            x=torch.cat((p,y))[None]
            outputs=self.model(x,use_cache=False).logits[0,p.numel()-1:-1]
            if method=='sft':
                labels=torch.cat((torch.full_like(p,-100),y))[None]
                reference+=F.cross_entropy(self.model(x).logits[0,:-1],labels[0,1:],ignore_index=-100,reduction='sum')
            else:
                with torch.no_grad():
                    old=self.model(x,use_cache=False).logits[0,p.numel()-1:-1].log_softmax(-1).gather(-1,y[:,None]).flatten()
                cur=outputs.log_softmax(-1).gather(-1,y[:,None]).flatten()
                ratio=(cur-old).exp()
                reference-=torch.minimum(advantage*ratio,advantage*ratio.clamp(.8,1.2)).sum()
        n=sum(len(y) for _,y in self.sequences)
        self.assertTrue(torch.allclose(numerator/n,reference/n,atol=1e-6))
        params=list(self.model.parameters())
        actual=torch.autograd.grad(numerator/n,params)
        expected=torch.autograd.grad(reference/n,params)
        for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)

    def test_sft_response_mask_and_unequal_lengths(self):self.compare('sft')
    def test_grpo_current_and_old_snapshot_gradients(self):self.compare('grpo')
