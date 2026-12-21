import numpy as np
import torch
from hare_lesson import HarePolicy, Lesson
from . import hare_fit, wolf_fit
from .base import P, R, C, run, save


def load(path, policy):
    policy.load_state_dict(torch.load(path, weights_only=True, map_location='cpu')['policy'])
    return policy.cuda().requires_grad_(False).eval()


def hare_path(v, s):
    return C/f'v{v}_h{s}'/'hares.pt'


def codes(hare):
    return hare.sender(torch.eye(2, device='cuda')).argmax(-1).tolist()


def heldout(folder, hare, v):
    # Match individual episodes across interventions. Stratify by true context.
    data = {}
    seed = P['lesson']
    for mode in ('normal', 'muted', 'swapped'):
        torch.manual_seed(seed)
        env = Lesson(8192, seed, 'cuda', holdout=True, symbols=v+1)
        cue, sent, _, success, *_ = env.episode(hare, mode)
        ix = torch.cat([torch.where(env.danger == d)[0][:2048] for d in (False, True)])
        assert ix.numel() == 4096
        assert torch.equal(cue[ix].argmax(1), env.danger[ix].long())
        if mode == 'normal':
            data.update(sent=sent[ix].cpu().numpy(), danger=env.danger[ix].cpu().numpy(),
                        positions_index=ix.cpu().numpy(), weights=hare.weights.cpu().numpy())
        else:
            assert np.array_equal(data['sent'], sent[ix].cpu().numpy())
        data[mode] = success[ix].cpu().numpy()
    np.savez_compressed(folder/'episodes.npz', **data)
    return codes(hare)


def train(v):
    hares = {}
    for s in P['hares2']:
        path = hare_path(v,s)
        run(path.parent.name, dict(seed=s, checkpoint=path, V=v, batch=2048, updates=100,
            penalty=.005, warmup=25, lr=[.015,.08], entropy=.003, epochs=3),
            lambda folder: hare_fit.train(path.parent, s, v+1))
        hares[s] = load(path, HarePolicy(v+1))
        run(f'lesson{v}_{s}', dict(seed=P['lesson'], checkpoint=path, batch=8192,
            per_context=2048, distances=[6,7]), lambda folder: heldout(folder, hares[s], v))
    first = P['hares2'][0]
    second = next((s for s in hares if codes(hares[s])[0] != codes(hares[first])[0]),
                  P['hares2'][1])
    pair = [first, second]
    save(R/f'pair{v}.json', pair)
    for s in P['wolves2']:
        path = C/f'v{v}_w{s}'
        run(path.name, dict(seed=s, checkpoint=path/'wolf.pt', V=v, batch=1024,
            updates=48, horizon=24, lr=.05, entropy=.005, hares=[hare_path(v,i) for i in pair]),
            lambda folder: wolf_fit.train(path, s, v+1, pair, [hares[i] for i in pair]))


if __name__ == '__main__':
    for v in P['vocab']:
        train(v)
