"""Move completed runs into a named project-local archive with a manifest."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent


def archive_runs(folders,name):
    destination=(ROOT/'archives'/name).resolve()
    if not destination.is_relative_to(ROOT/'archives') or destination==ROOT/'archives':
        raise ValueError('Archive name must stay inside archives')
    sources=[Path(f).resolve() for f in folders]
    for source in sources:
        if source.parent!=ROOT/'runs' or not source.is_dir():
            raise ValueError('Choose run folders directly inside runs')
        if (destination/'runs'/source.name).exists():
            raise ValueError('An archived run already has this name')
        profile=json.loads((source/'profile.json').read_text(encoding='utf8'))
        import torch
        saved=torch.load(source/'checkpoints/latest.pt',map_location='cpu',weights_only=True)
        if saved['world_steps']<profile['total_steps']:
            raise ValueError('Finish or stop and document the run before archiving it')
    (destination/'runs').mkdir(parents=True,exist_ok=True)
    records=[]
    for source in sources:
        target=destination/'runs'/source.name
        shutil.move(str(source),str(target))
        records.append(dict(source=source.relative_to(ROOT).as_posix(),destination=target.relative_to(ROOT).as_posix()))
    path=destination/'manifest.jsonl'
    with path.open('a',encoding='utf8') as out:
        out.write(json.dumps(dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),moves=records),ensure_ascii=False)+'\n')
    return destination
