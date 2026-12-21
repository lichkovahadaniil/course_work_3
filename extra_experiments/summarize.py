import csv
import json
from collections import defaultdict
import numpy as np
from .base import P, R, C
from .metrics import information, stable, interval
from .strategies import BASELINES

NAMES = (*BASELINES[:-1], 'Neural', 'Oracle')
GROUPS = ('familiar','novel','all')


def write(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (R/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def vocabulary():
    rows = []
    for v in P['vocab']:
        for s in P['hares2']:
            path = R/f'lesson{v}_{s}'
            with np.load(path/'episodes.npz') as x:
                counts = np.array([np.bincount(x['sent'][x['danger']==d], minlength=v+1)
                                   for d in (0,1)])
                food_code, alarm_code = json.loads((path/'config.json').read_text())['result']
                row = dict(V=v, seed=s, food_code=food_code, alarm_code=alarm_code,
                           **information(counts))
                for i,key in enumerate(['food','alarm']):
                    row[key+'_mode'] = counts[i].argmax()
                    for mode in ['normal','muted','swapped']:
                        row[key+'_'+mode] = x[mode][x['danger']==i].mean()
                row['oracle'] = 1+x['weights'][3:].argmax()
            curve = np.loadtxt(C/f'v{v}_h{s}'/'learning.csv',delimiter=',',skiprows=1)
            for j,key in enumerate(['food','escape'],1):
                row[key+'_end'] = curve[-10:,j].mean()
                row[key+'_change'] = curve[-10:,j].mean()-curve[-20:-10,j].mean()
            rows.append(row)
    write('vocabulary', rows)
    return rows


def read(prefix, seed, names):
    rows = {}
    for name in names:
        path = R/f'{prefix}_{seed}_{name}'
        cfg = json.loads((path/'config.json').read_text())['settings']
        with np.load(path/'raw.npz') as x:
            action = x['action']
            eaten, caught, hunger = x['grid'].T.astype(float)
            hit = x['caught']
            rows[name] = dict(capture=hit.mean(1), food=(action==cfg['food']).mean(1),
                attraction=(action==cfg['oracle']).mean(1), cum=hit.mean(1).cumsum(),
                at8=hit[:8].sum(0,dtype=float), at30=hit.sum(0,dtype=float),
                meals=eaten, caught=caught, hunger=hunger, deaths=caught+hunger)
    return rows, cfg


def summarize(prefix, seeds):
    neural = ['Neural'+str(i) for i in P['wolves1' if prefix=='s1' else 'wolves2']]
    names = [*BASELINES,*neural]
    data = {}
    groups = defaultdict(list)
    for s in seeds:
        data[s], cfg = read(prefix,s,names)
        for g in ('all','familiar' if cfg['familiar'] else 'novel',str(s)):
            groups[g].append(s)
    curves, paired, detail, summary = [], [], [], []
    for group, ids in groups.items():
        by_name = {n:{k:np.mean([data[s][n][k] for s in ids],0)
                      for k in data[ids[0]][n]} for n in names}
        for n,d in by_name.items():
            for ref in ('Silent','Random','Oracle'):
                sign = -1 if ref=='Oracle' else 1
                for key in ('at8','at30','meals','caught','hunger','deaths','cum'):
                    d[key+'_'+ref] = sign*(d[key]-by_name[ref][key])
        for label in NAMES:
            models = neural if label=='Neural' else [label]
            meta = dict(stage=prefix,group=group,strategy=label)
            row = dict(meta)
            series = [dict(meta,hunt=i+1) for i in range(30)]
            for name in models:
                d = by_name[name]
                detail.append(dict(meta,model=name,**{k:x.mean() for k,x in d.items() if len(x)!=30}))
            for key in by_name[models[0]]:
                values = np.stack([by_name[n][key] for n in models])
                if values.shape[1]==30:
                    stats = interval(values, True) if len(models)>1 else [values[0]]
                    for i,r in enumerate(series):
                        for suffix,a in zip(['','_lo','_hi'],stats):
                            r[key+suffix] = a[i]
                    if key in ('food','attraction'):
                        times = [stable(data[s][n][key]) for n in models for s in ids]
                        valid = [x for x in times if x<=30]
                        row[key+'_reached'] = len(valid)/len(times)
                        row[key+'_median'] = np.median(valid) if valid else np.nan
                        row[key+'_mean'] = np.mean(valid) if valid else np.nan
                else:
                    per_seed = values.mean(1)
                    row[key] = per_seed.mean()
                    if len(models)>1:
                        _,row[key+'_lo'],row[key+'_hi'] = interval(per_seed,True)
                    if '_' in key:
                        m,lo,hi = interval(values.mean(0))
                        paired.append(dict(meta,metric=key,worlds=values.shape[1],mean=m,lo=lo,hi=hi))
            summary.append(row)
            curves.extend(series)
    return summary,curves,paired,detail


def collect():
    blocks = [summarize('s1',P['original'])]
    blocks += [summarize(f'v{v}',P['hares2']) for v in P['vocab']]
    merged = [sum(items,[]) for items in zip(*blocks)]
    for name,rows in zip(['summary','curves','paired','per_seed'],merged):
        write(name,rows)
    return *merged[:2], vocabulary()


if __name__ == '__main__':
    collect()

