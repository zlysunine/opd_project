"""One FSDP update on one on-policy batch, with durable FP32 shards for exact restart."""
from functools import partial
import argparse
import os
import time
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint as recompute
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from scripts.research.common import load_verl_utility, opsd, file_hash
from .common import RUN, BASE, CFG, checkpoint, rows, write

dynamic_metrics = load_verl_utility('opd_metrics').compute_opd_dynamic_metrics

class Distillation(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, student, teacher, response):
        def hidden(prompt):
            sequence = torch.cat((prompt, response)).unsqueeze(0)
            h = self.policy.model(input_ids=sequence,use_cache=False).last_hidden_state
            return h[:,prompt.numel()-1:-1]
        self.policy.eval()
        with torch.no_grad():
            target = hidden(teacher)
        self.policy.train()
        actor = hidden(student)
        head = self.policy.get_output_embeddings()
        def chunk_loss(s,t):
            p = head(s)
            with torch.no_grad():
                q = head(t)
            mask = torch.ones_like(p[...,0],dtype=torch.bool)
            return opsd.forward_kl_sum(p,q,mask,chunk_size=16,checkpoint_chunks=False)
        total = actor.reshape(-1)[:0].sum().float()
        sums = {}
        for start in range(0,response.numel(),128):
            s,t = actor[:,start:start+128],target[:,start:start+128]
            total = total + recompute(chunk_loss,s,t,use_reentrant=False)
            with torch.no_grad():
                lp = head(s).float().log_softmax(-1)
                lq = head(t).float().log_softmax(-1)
                sv,ids = lp.topk(16)
                ti = lq.topk(16).indices
                mask = (ids.unsqueeze(-1)==ti.unsqueeze(-2)).any(-1)
                values = dynamic_metrics(sv,lq.gather(-1,ids),mask,torch.ones_like(sv[...,0],dtype=torch.bool),
                                        -(lp.exp()*lp).sum(-1),-(lq.exp()*lq).sum(-1))
                nonempty = int(mask.any(-1).sum())
                for k,v in values.items():
                    if k=='opd/valid_response_tokens':
                        continue
                    n = nonempty if k=='opd/overlap_token_advantage' else s.size(1)
                    stats = sums.setdefault(k,[0.,0])
                    stats[0] += v*n
                    stats[1] += n
        return total,sums

def update(step):
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    world = dist.get_world_size()
    assert world == CFG['gpus'] == 8
    torch.manual_seed(CFG['seed']+rank)
    tic = time.monotonic()
    folder = RUN/f'step_{step:02d}'
    folder.mkdir(exist_ok=True,parents=True)
    previous = RUN/f'step_{step-1:02d}'
    if step>1 and not (previous/'complete.json').exists():
        raise ValueError('Previous update not committed')
    if (folder/'complete.json').exists():
        raise ValueError('Update already committed')
    trajectories = rows(folder/'rollouts.jsonl')
    import json
    schedule = json.loads((RUN/'schedule.json').read_text())[step-1]
    assert len(set(schedule)) == 8
    assert len(trajectories)==64
    assert sorted((r['problem_id'],r['sample']) for r in trajectories)==sorted((p,i) for p in schedule for i in range(8))
    source_digest=file_hash(checkpoint(step-1)/'model.safetensors') if rank==0 else None
    check=[source_digest]
    dist.broadcast_object_list(check,src=0)
    assert all(r['checkpoint_sha256']==check[0] for r in trajectories)
    policy=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,attn_implementation='sdpa',local_files_only=True)
    total=sum(p.numel() for p in policy.parameters())
    trainable=sum(p.numel() for p in policy.parameters() if p.requires_grad)
    assert total==trainable and policy.get_input_embeddings().weight.requires_grad and policy.get_output_embeddings().weight.requires_grad
    assert all(all(p.requires_grad for p in b.parameters()) for b in policy.model.layers)
    assert not any('lora' in n for n,_ in policy.named_parameters())
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    policy.config.use_cache=False
    wrapper=FSDP(Distillation(policy),auto_wrap_policy=partial(transformer_auto_wrap_policy,transformer_layer_cls={Qwen3DecoderLayer}),
                 device_id=rank,mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
                 limit_all_gathers=True)
    opt=torch.optim.AdamW(wrapper.parameters(),lr=CFG['lr'],betas=tuple(CFG['betas']),eps=CFG['eps'],
                          weight_decay=CFG['weight_decay'],fused=True)
    def shards():
        return [(n,p) for n,p in wrapper.named_parameters()]
    if step>1:
        state=torch.load(previous/f'rank{rank}.pt',map_location='cpu',weights_only=True,mmap=True)
        assert state['step']==step-1 and state['world']==world and list(state['params'])==[n for n,p in shards()]
        with torch.no_grad():
            for n,p in shards():
                p.copy_(state['params'][n])
        opt.load_state_dict(state['optim'])
        assert all(int(v['step'])==step-1 for v in opt.state.values())
        del state
    from .common import prompt
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    train={r['problem_id']:r for r in rows(RUN/'data/train.jsonl')}
    n_global=sum(len(r['response_ids']) for r in trajectories)
    loss_sum=0.
    teacher_tokens=0
    metric_sums={}
    fw=bw=0.
    # Interleave lengths for load balance. Every rank executes eight backward collectives.
    local=sorted(trajectories,key=lambda r:len(r['response_ids']),reverse=True)[rank::world]
    opt.zero_grad(set_to_none=True)
    for r in local:
        row=train[r['problem_id']]
        def ids(text):
            return torch.tensor(tokenizer.encode(text,add_special_tokens=False),device=rank)
        student=ids(prompt(row['question']))
        teacher=ids(prompt(row['question'],row['privilege_text']))
        response=torch.tensor(r['response_ids'],device=rank)
        assert student.tolist()==r['prompt_ids'] and 0<response.numel()<=16384 and max(student.numel(),teacher.numel())<=2048
        teacher_tokens += response.numel()+teacher.numel()
        torch.cuda.synchronize()
        start=time.monotonic()
        loss,stats=wrapper(student,teacher,response)
        assert torch.isfinite(loss)
        loss_sum+=loss.item()
        fw+=time.monotonic()-start
        start=time.monotonic()
        (loss*(world/n_global)).backward()
        torch.cuda.synchronize()
        bw+=time.monotonic()-start
        for key,(value,count) in stats.items():
            pair=metric_sums.setdefault(key,[0.,0])
            pair[0]+=value
            pair[1]+=count
    grad=wrapper.clip_grad_norm_(CFG['grad_clip'])
    assert torch.isfinite(grad) and grad.item()>0
    # Compare the actual FP32 shard before/after the one optimizer update.
    before=[p.detach().cpu().clone() for _,p in shards()]
    opt.step()
    assert all(int(v['step'])==step for v in opt.state.values())
    changed=sum(int(torch.count_nonzero(p.detach()-old.to(p.device))) for (_,p),old in zip(shards(),before))
    del before
    sums=torch.tensor([loss_sum,teacher_tokens,changed],device=rank,dtype=torch.float64)
    dist.all_reduce(sums)
    assert sums[2]>0
    state={'step':step,'world':world,'params':{n:p.detach().cpu() for n,p in shards()},'optim':opt.state_dict()}
    temp=folder/f'rank{rank}.partial'
    torch.save(state,temp)
    temp.replace(folder/f'rank{rank}.pt')
    del state
    dist.barrier()
    sync_started=time.monotonic()
    with FSDP.state_dict_type(wrapper, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        full=wrapper.state_dict()
    if rank==0:
        export=checkpoint(step)
        export.mkdir(exist_ok=True)
        weights={k.removeprefix('policy.'):v.to(torch.bfloat16).contiguous() for k,v in full.items() if k!='policy.lm_head.weight'}
        assert policy.config.tie_word_embeddings and 'model.embed_tokens.weight' in weights
        assert sum(v.numel() for v in weights.values())==total
        save_file(weights,export/'model.safetensors',metadata={'format':'pt'})
        policy.config.use_cache=True
        policy.config.save_pretrained(export)
        tokenizer.save_pretrained(export)
        policy.generation_config.save_pretrained(export)
        del weights
    del full
    dist.barrier()
    sync_seconds=time.monotonic()-sync_started
    evidence=[None]*world
    dist.all_gather_object(evidence,dict(rank=rank,metrics=metric_sums,forward_seconds=fw,backward_seconds=bw,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    if rank==0:
        reduced={}
        for key in set.union(*(set(e['metrics']) for e in evidence)):
            pairs=[e['metrics'][key] for e in evidence if key in e['metrics']]
            reduced[key]=sum(v for v,n in pairs)/sum(n for v,n in pairs)
        for e in evidence:e.pop('metrics')
        write(folder/'complete.json',dict(step=step,source_sha256=check[0],policy_sha256=file_hash(checkpoint(step)/'model.safetensors'),
             total_parameters=total,trainable_parameters=trainable,unique_question_ids=schedule,rollouts=64,optimized_tokens=n_global,
             teacher_forward_tokens=int(sums[1]),forward_kl=float(sums[0])/n_global,grad_norm=float(grad),changed_fp32_elements=int(sums[2]),
             rank_measurements=evidence,policy_sync_export_seconds=sync_seconds,metrics=reduced,optimizer_updates=step,update_process_seconds=time.monotonic()-tic))
    dist.barrier()
    dist.destroy_process_group()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',type=int)
    update(parser.parse_args().step)
