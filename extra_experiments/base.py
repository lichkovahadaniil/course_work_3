import json
from pathlib import Path
from time import perf_counter
import torch

ROOT = Path('extra_experiments')
P = json.loads((ROOT/'configs/protocol.json').read_text(encoding='utf-8-sig'))
R, C = ROOT/'results', ROOT/'checkpoints'


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding='utf8')


def run(name, settings, job):
    folder = R/name
    folder.mkdir(parents=True, exist_ok=True)
    config = folder/'config.json'
    if config.exists():
        old = json.loads(config.read_text())
        if 'seconds' in old:
            assert old['settings'] == json.loads(json.dumps(settings, default=str))
            return
    meta = dict(settings=settings, torch=torch.__version__, gpu=torch.cuda.get_device_name())
    save(config, meta)
    torch.cuda.synchronize()
    t = perf_counter()
    result = job(folder)
    torch.cuda.synchronize()
    meta.update(seconds=perf_counter()-t, result=result)
    save(config, meta)
    print(name, round(meta['seconds'], 2), result, flush=True)

