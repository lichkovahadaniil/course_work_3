"""Estimate per-action capture rates using only randomized trials."""
import numpy as np
from .base import R, P
from .summarize import write


def by_action():
    rows = []
    for v in P['vocab']:
        for s in P['hares2']:
            with np.load(R/f'v{v}_{s}_Random'/'raw.npz') as x:
                a, c = x['action'], x['caught']
            with np.load(R/f'lesson{v}_{s}'/'episodes.npz') as e:
                food = e['sent'][~e['danger']]
                weight = e['weights'][3:]
            for j in range(1,v+1):
                rows.append(dict(V=v,seed=s,symbol=j,weight=float(weight[j-1]),
                    food_share=(food==j).mean(), trials=(a==j).sum(),capture=c[a==j].mean()))
    write('by_action',rows)
    return rows

