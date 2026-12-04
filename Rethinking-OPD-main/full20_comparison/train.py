"""Full-parameter FSDP. Each scheduled batch triggers exactly one globally token-weighted update."""
import os
import sys
import time
from functools import partial
from collections import defaultdict
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint as recompute
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from safetensors.torch import save_file
from scripts.research.common import file_hash, opsd
from opsd_full20.generation import grade_answer
from .common import BASE, CFG, OPSD, root, checkpoint, read, rows, write, write_rows, prompt


class Objective(torch.nn.Module):
    def __init__(self,policy,method):
        super().__init__()
        self.policy=policy
        self.method=method

    def forward(self,inputs,targets,advantage):
        sequence=torch.cat((inputs,targets))[None]
        hidden=self.policy.model(input_ids=sequence,use_cache=False).last_hidden_state[0,inputs.numel()-1:-1]
        head=self.policy.get_output_embeddings()
        def segment(h,y):
            logits=head(h).float()
            if self.method=='sft':
                return F.cross_entropy(logits,y,reduction='sum'),logits.new_zeros(())
            logprobs=logits.log_softmax(-1)
            chosen=logprobs.gather(-1,y[:,None]).squeeze(-1)
            # Exactly one optimizer step per generation snapshot, no dropout or
            # intermediate updates. The detached pre-update actor is the old policy.
            losses,_,_,_=opsd.clipped_surrogate_terms(chosen,chosen.detach(),advantage,.2,.2,3.)
            with torch.no_grad(): entropy=-(logprobs.exp()*logprobs).sum()
            return losses.sum(),entropy
        total=hidden.reshape(-1)[:0].sum().float()
        entropy=total.detach()
        for offset in range(0,len(targets),128):
            loss,ent=recompute(segment,hidden[offset:offset+128],targets[offset:offset+128],use_reentrant=False)
            total=total+loss
            entropy=entropy+ent.detach()
        return total,entropy


def training_batch(method,step,tokenizer,train,schedule,sha):
    folder=root(method)/f'step_{step:02d}'
    group=schedule[step-1]
    if method=='sft':
        batch=[]
        for k in group:
            q=train[k]; target=tokenizer.encode(q['privilege_text'],add_special_tokens=False)
            assert target and q['privilege_text'].strip()
            if target[-1]!=tokenizer.eos_token_id:target.append(tokenizer.eos_token_id)
            batch.append(dict(problem_id=k,sample=0,checkpoint_sha256=sha,response_ids=target,
                              prompt_ids=tokenizer.encode(prompt(q['question']),add_special_tokens=False)))
        return batch,{}
    batch=rows(folder/'rollouts.jsonl')
    rewards=defaultdict(list)
    for rec in batch:
        q=train[rec['problem_id']]
        grade=grade_answer(rec['response_text'],q,rec['truncated'])
        rec['reward']=float(grade['correct']);rewards[rec['problem_id']].append(rec['reward'])
    avg={};std={}
    for k,values in rewards.items():
        assert len(values)==8
        v=torch.tensor(values,dtype=torch.float32);avg[k]=v.mean().item();std[k]=v.std().item()
    for rec in batch:
        k=rec['problem_id'];rec['advantage']=(rec['reward']-avg[k])/(std[k]+1e-6)
    return batch,dict(reward=sum(avg.values())/8,zero_variance_group_fraction=sum(x==0 for x in std.values())/8)


def train_run(method,start,end):
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
    world=dist.get_world_size();assert world==8
    torch.manual_seed(CFG['seed']+rank)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    questions={q['problem_id']:q for q in rows(OPSD/'data/train.jsonl')}
    schedule=read(OPSD/'schedule.json')
    policy=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,attn_implementation='sdpa',local_files_only=True)
    total=sum(p.numel() for p in policy.parameters())
    assert total==1720574976 and all(p.requires_grad for p in policy.parameters())
    assert not any('lora' in k for k,_ in policy.named_parameters())
    assert not policy.config.attention_dropout
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.config.use_cache=False
    wrapper=FSDP(Objective(policy,method),auto_wrap_policy=partial(transformer_auto_wrap_policy,transformer_layer_cls={Qwen3DecoderLayer}),
                 device_id=rank,mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
                 limit_all_gathers=True)
    wrapper.train()
    assert policy.training and policy.is_gradient_checkpointing and all(block.training for block in policy.model.layers)
    opt=torch.optim.AdamW(wrapper.parameters(),lr=CFG['lr'],betas=tuple(CFG['betas']),eps=CFG['eps'],weight_decay=CFG['weight_decay'],fused=True)
    parameters=dict(wrapper.named_parameters())
    if start>1:
        prev=root(method)/f'step_{start-1:02d}';assert read(prev/'complete.json')['step']==start-1
        state=torch.load(prev/f'rank{rank}.pt',map_location='cpu',mmap=True,weights_only=True)
        assert state['step']==start-1 and set(state['params'])==set(parameters)
        with torch.no_grad():
            for k,p in parameters.items():p.copy_(state['params'][k])
        opt.load_state_dict(state['optim']);del state
    sha=[file_hash(checkpoint(method,start-1)/'model.safetensors') if rank==0 else None]
    dist.broadcast_object_list(sha,src=0)
    for step in range(start,end+1):
        tic=time.monotonic();folder=root(method)/f'step_{step:02d}'
        folder.mkdir(exist_ok=True,parents=True);assert not (folder/'complete.json').exists()
        batch,metrics=training_batch(method,step,tok,questions,schedule,sha[0])
        n_per=1 if method=='sft' else 8
        assert sorted((r['problem_id'],r['sample']) for r in batch)==sorted((k,i) for k in schedule[step-1] for i in range(n_per))
        for r in batch:
            assert r['checkpoint_sha256']==sha[0] and r['prompt_ids']==tok.encode(prompt(questions[r['problem_id']]['question']),add_special_tokens=False)
            assert 0<len(r['prompt_ids'])<=2048 and 0<len(r['response_ids'])<=16384
        n=sum(len(r['response_ids']) for r in batch)
        if rank==0:write_rows(folder/'training_examples.jsonl',batch)
        opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats(rank)
        tally=torch.zeros(3,dtype=torch.float64,device=rank)
        for r in sorted(batch,key=lambda r:-len(r['response_ids']))[rank::world]:
            x=torch.tensor(r['prompt_ids'],device=rank);y=torch.tensor(r['response_ids'],device=rank)
            adv=torch.tensor(r.get('advantage',0.),device=rank)
            loss,ent=wrapper(x,y,adv)
            assert torch.isfinite(loss)
            (loss*(world/n)).backward()
            tally[0]+=loss.detach();tally[1]+=ent;tally[2]+=len(y)
        dist.all_reduce(tally);assert int(tally[2])==n
        grad=wrapper.clip_grad_norm_(CFG['grad_clip']);assert torch.isfinite(grad)
        before=[p.detach().cpu().clone() for p in parameters.values()]
        opt.step()
        assert all(int(v['step'])==step for v in opt.state.values())
        changed=torch.stack([torch.count_nonzero(p.detach()-v.to(p.device)) for p,v in zip(parameters.values(),before)]).sum()
        dist.all_reduce(changed);del before
        assert changed.item()>0 or (method=='grpo' and metrics['zero_variance_group_fraction']==1)
        state=dict(step=step,params={k:p.detach().cpu() for k,p in parameters.items()},optim=opt.state_dict())
        temp=folder/f'rank{rank}.partial';torch.save(state,temp);temp.replace(folder/f'rank{rank}.pt');del state
        with FSDP.state_dict_type(wrapper,StateDictType.FULL_STATE_DICT,FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
            full=wrapper.state_dict()
        previous=sha[0]
        if rank==0:
            dest=checkpoint(method,step);dest.mkdir(exist_ok=True)
            weights={k.removeprefix('policy.'):v.to(torch.bfloat16).contiguous() for k,v in full.items() if k!='policy.lm_head.weight'}
            assert policy.config.tie_word_embeddings and sum(v.numel() for v in weights.values())==total
            save_file(weights,dest/'model.safetensors',metadata={'format':'pt'})
            policy.config.use_cache=True;policy.config.save_pretrained(dest);policy.config.use_cache=False
            tok.save_pretrained(dest);policy.generation_config.save_pretrained(dest);del weights
            sha[0]=file_hash(dest/'model.safetensors')
        del full
        dist.broadcast_object_list(sha,src=0)
        peak=torch.tensor(torch.cuda.max_memory_reserved(rank)/2**20,device=rank);dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        metrics['ce' if method=='sft' else 'policy_loss']=float(tally[0])/n
        if method=='grpo':metrics['entropy']=float(tally[1])/n
        if rank==0:
            write(folder/'complete.json',dict(method=method,step=step,optimizer_updates=step,source_sha256=previous,policy_sha256=sha[0],
                    total_parameters=total,trainable_parameters=total,changed_fp32_elements=int(changed),grad_norm=float(grad),optimized_tokens=n,
                    rollout_tokens=n if method=='grpo' else 0,unique_question_ids=schedule[step-1],sequences=len(batch),metrics=metrics,
                    activation_checkpointing=policy.is_gradient_checkpointing and policy.training,peak_reserved_mib=float(peak),update_process_seconds=time.monotonic()-tic))
            print(method,step,metrics,n,flush=True)
        dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':train_run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
