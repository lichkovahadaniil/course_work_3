import json
from shutil import copyfile
import numpy as np
import ecosystem_eval
import wolf_eval
import wolf_train
from extra_experiments.base import P, R, C, run, Path

source = Path('runs/wolf_lure_v2_93')
paths = [f'runs/hare_calls_v3_{s}/hares.pt' for s in P['original']]


def check(folder):
    if not (folder/'wolf.pt').exists():
        copyfile(source/'wolf.pt', folder/'wolf.pt')
    wolf_eval.evaluate(folder)
    new = json.loads((folder/'evaluation_2843.json').read_text())
    old = json.loads((source/'evaluation.json').read_text())
    return dict(exact=new == old)


def compare(folder):
    ecosystem_eval.run(folder/'map', hare_seed=s, seed=seed)
    return {m: int(np.count_nonzero(np.load(folder/'map'/f'{m}.npy') !=
            np.load(f'runs/map_eval_{s}/{m}.npy'))) for m in ecosystem_eval.MODES}


if __name__ == '__main__':
    run('reference', dict(seed=2843, wolf=source/'wolf.pt', hares=paths, batch=4096), check)
    for s in (42, 37):
        seed = 3571 if s == 42 else 5897
        run(f'ref{s}' if s == 42 else 'ref37_5897', dict(seed=seed, hare=s, batch=2048, steps=300,
                            wolf=source/'wolf.pt', hares=paths[:2]), compare)
    for s in P['wolves1']:
        path = C/f's1_w{s}'
        run(path.name, dict(seed=s, checkpoint=path/'wolf.pt', hares=paths[:2],
            batch=1024, updates=48, horizon=8, lr=.05, entropy=.005),
            lambda folder: wolf_train.train(path, seed=s))


