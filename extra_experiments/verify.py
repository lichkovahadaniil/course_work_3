"""Audit the saved per-world arrays without launching a new fit."""
import json
import numpy as np
from .base import P, R, C
from .strategies import BASELINES


def verify():
    assert json.loads((R/'reference/config.json').read_text())['result']['exact']
    for name in ('ref42','ref37_5897'):
        assert not any(json.loads((R/name/'config.json').read_text())['result'].values())
    for stage in ['s1','v2','v4','v8']:
        first = stage=='s1'
        v = 2 if first else int(stage[1:])
        wolves = P['wolves1' if first else 'wolves2']
        for w in wolves:
            path = C/f'{stage}_w{w}'
            assert (path/'wolf.pt').exists()
            assert np.loadtxt(path/'learning.csv',delimiter=',',skiprows=1).shape == (48,10 if first else 26)
        for s in P['original' if first else 'hares2']:
            if not first:
                path = C/f'{stage}_h{s}'
                assert np.loadtxt(path/'learning.csv',delimiter=',',skiprows=1).shape == (100,3)
                with np.load(R/f'lesson{v}_{s}'/'episodes.npz') as ep:
                    assert ep['danger'].sum()==2048 and len(ep['sent'])==4096
            for name in [*BASELINES,*[f'Neural{w}' for w in wolves]]:
                path = R/f'{stage}_{s}_{name}'
                meta = json.loads((path/'config.json').read_text())
                assert meta['seconds']>0
                with np.load(path/'raw.npz') as raw:
                    a, c, m = raw['action'], raw['caught'], raw['grid']
                    assert a.shape==c.shape==(30,4096)
                    assert a.max()<=v and c.max()<=1
                    assert m.shape==((2048 if first else 1024),3) and m.min()>=0
                    if name=='UCB1':
                        assert (np.sort(a[:v+1],axis=0)==np.arange(v+1)[:,None]).all()
                    if name=='Silent':
                        assert not a.any()
                    if name=='Random':
                        assert a.min()==1
                    if name=='Oracle':
                        assert (a==meta['settings']['oracle']).all()
                    if first and s==42 and name in ('Silent','Random'):
                        mode = 'no_wolf' if name=='Silent' else 'random_wolf'
                        assert np.array_equal(m,np.load(R/'ref42/map'/f'{mode}.npy')[:,:3])
        print(stage,'OK')


if __name__=='__main__':
    verify()

