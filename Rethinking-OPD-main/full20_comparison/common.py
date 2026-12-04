import json
from pathlib import Path
from opsd_full20.common import BASE, CFG, ROOT, RUN as OPSD, rows, write, write_rows, prompt

HERE=Path(__file__).resolve().parent
OUT=HERE/'run'
METHODS=('sft','grpo')
def root(method):
    if method not in METHODS: raise ValueError(method)
    return OUT/method
def checkpoint(method,step):
    return BASE if step==0 else root(method)/f'step_{step:02d}/policy'
def read(path):
    return json.loads(path.read_text())
def setup():
    from scripts.research.common import checkpoint_identity,file_hash
    expected=read(OPSD/'new_probe/complete.json')['identity']['checkpoint_hash']
    assert checkpoint_identity(BASE)==expected
    schedule=read(OPSD/'schedule.json')
    assert len(schedule)==20 and len({k for batch in schedule for k in batch})==160
    for method in METHODS:
        config=dict(CFG,method=method,training_sequences_per_question=1 if method=='sft' else 8,
                    loss_type='response_cross_entropy' if method=='sft' else 'vanilla_clipped_policy_loss',
                    teacher_update_policy=None,teacher_temperature=None,rollouts=0 if method=='sft' else 8,
                    schedule_sha256=file_hash(OPSD/'schedule.json'),base_identity=expected)
        if method=='grpo': config.update(clip_low=.2,clip_high=.2,dual_clip=3.,adv_std_correction=1,adv_eps=1e-6,
                                        ppo_epochs=1,reward='verified_answer_0_or_1',entropy_coeff=0,kl_coeff=0)
        dest=root(method);dest.mkdir(exist_ok=True,parents=True)
        write(dest/'config.json',config)
        for name in ('data','schedule.json','new_probe'):
            p=dest/name
            if not p.exists():p.symlink_to(OPSD/name)
            assert p.resolve()==(OPSD/name).resolve()
