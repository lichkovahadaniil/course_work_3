import numpy as np


def entropy(p):
    p = np.asarray(p)
    x = p[p > 0]
    return float(-x @ np.log2(x))


def information(counts):
    counts = np.asarray(counts, dtype=float)
    result = {}
    for label, table in [('all',counts), ('active',counts[:,1:])]:
        size = table.sum()
        mass = table.sum(1)
        conditional = np.divide(table, mass[:,None], out=np.zeros_like(table),
                                where=mass[:,None]>0)
        if size:
            h = entropy(table.sum(0)/size)
            hc = entropy(mass/size)
            within = float(mass @ [entropy(row) for row in conditional]/size)
            mi = max(0., h-within)
            assert mi <= min(h,hc)+1e-10
        else:
            h = hc = within = mi = np.nan
        result.update({f'{label}_{k}':x for k,x in dict(H=h, norm=h/np.log2(table.shape[1]),
            HC=hc, within=within, I=mi).items()})
    result['effective'] = 2**result['active_H']
    result['union'] = int((conditional>.05).any(0).sum())
    for i,c in enumerate(('food','alarm')):
        result[c+'_silence'] = counts[i,0]/counts[i].sum()
        result[c+'_used'] = int((conditional[i]>.05).sum())
        result[c+'_active_n'] = int(mass[i])
        for j,p in enumerate(conditional[i],1):
            result[f'{c}_{j}'] = p if mass[i] else np.nan
    return result


def stable(curve):
    bad = np.flatnonzero(curve < .90)
    return 1 if not len(bad) else int(bad[-1]+2)


def interval(values, training=False):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean(axis=0)
    multiplier = {10:2.262157,5:2.776445}[n] if training else 1.96
    margin = multiplier*values.std(axis=0, ddof=1)/np.sqrt(n)
    return mean, mean-margin, mean+margin

