"""Run a saved research profile. Each job has its own directory."""
import json
from dataclasses import asdict
from pathlib import Path
import sys
import math
from config import research, PPOConfig, EnvConfig


def preset(bonus=2.):
    return dict(environment=asdict(research(batch_size=384,help_reward=bonus)),
                ppo=asdict(PPOConfig(rollout_steps=256,sequence_length=64,minibatches=12)),
                total_steps=10_000_000, amp=True, checkpoint_every=5,
                max_seconds=None,source=None,resume=False,name="")


def label(e):
    stage=dict(chase="Зайцы против преследователя",listen="Подслушивание",lure="Проверка приманки",joint="Совместное обучение")[e.stage]
    channel="тишина" if e.muted else ("закрытый" if e.channel_mode=="closed" else "открытый")
    return f"{stage} · {channel} · помощь {e.help_reward:+g} · цена {e.c_signal:g} · seed {e.seed}"


def validate_job(job):
    """Validate before creating a run or allocating CUDA buffers."""
    e,p=EnvConfig(**job['environment']),PPOConfig(**job['ppo'])
    if type(job['total_steps']) is not int or job['total_steps']<1:
        raise ValueError('Total steps must be a positive integer')
    if type(job['checkpoint_every']) is not int or job['checkpoint_every']<1:
        raise ValueError('Checkpoint interval must be a positive integer')
    limit=job.get('max_seconds')
    if limit is not None and (not math.isfinite(limit) or limit<=0):
        raise ValueError('Time budget must be positive and finite')
    if p.minibatches>e.batch_size*min(e.n_prey,e.n_pred)*p.rollout_steps//p.sequence_length:
        raise ValueError('Too many minibatches for the number of recurrent sequences')
    if e.stage in ('listen','lure') and not job.get('source'):
        raise ValueError('Select trained hare weights for the frozen-hare stage')
    if e.device=='cpu' and job['amp']:
        raise ValueError('BF16 training requires CUDA')
    if job.get('source'):
        path=Path(job['source']).resolve()
        if not path.is_relative_to(Path(__file__).resolve().parent) or not path.is_file():
            raise ValueError('Initial checkpoint must be inside the project')
        import torch
        saved=torch.load(path,map_location='cpu',weights_only=True)
        old=EnvConfig(**saved['env_config'])
        for name in ('version','symbols','prey_vision','pred_vision','hidden_size'):
            if getattr(e,name)!=getattr(old,name):
                raise ValueError(f'Checkpoint has incompatible {name}')
        if p.use_attention!=saved['ppo_config']['use_attention']:
            raise ValueError('Checkpoint has a different attention architecture')
    return e,p


def run(folder,job):
    from train import train, CODE_SNAPSHOT
    from hashlib import sha256
    import torch
    folder=Path(folder).resolve()
    if not folder.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError('Run directory must be inside the project')
    e,p=validate_job(job)
    if not job['name']:
        job['name']=label(e)
    if e.device=='cpu':
        torch.set_num_threads(2)
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'profile.json').open('x',encoding='utf8') as out:
        json.dump(job,out,ensure_ascii=False,indent=2)
    (folder/'source').mkdir()
    for name,content in CODE_SNAPSHOT.items():
        (folder/'source'/name).write_bytes(content)
    (folder/'code.json').write_text(json.dumps({f:sha256(content).hexdigest()
                                              for f,content in CODE_SNAPSHOT.items()}))
    status=folder/'status.json'
    import os
    def publish(state,**details):
        temporary=folder/'status.tmp'
        temporary.write_text(json.dumps(dict(state=state,pid=os.getpid(),**details)),encoding='utf8')
        temporary.replace(status)
    publish('running')
    try:
        train(e,p,folder,**{k:v for k,v in job.items() if k not in ('environment','ppo','name','extra')})
    except BaseException as error:
        publish('failed',error=f'{type(error).__name__}: {error}')
        raise
    else:
        saved=torch.load(folder/'checkpoints/latest.pt',map_location='cpu',weights_only=True)
        publish('completed' if saved['world_steps']>=job['total_steps'] else 'stopped',
                world_steps=saved['world_steps'])


if __name__=='__main__':
    folder=Path(sys.argv[1])
    run(folder,json.loads((folder/'job.json').read_text(encoding='utf8')))

