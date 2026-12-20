"""Compare urgent training with 80- and 16-step episodes at a 15-step horizon."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from config import EnvConfig
from prey_report import episode_delta

ROOT=Path(__file__).resolve().parent


def main():
    a=ROOT/'runs/prey_gap_urgent_seed42'
    b=ROOT/'runs/prey_gap_short_seed42'
    old,new=[json.loads((p/'profile.json').read_text(encoding='utf8')) for p in (a,b)]
    x,y=EnvConfig(**old['environment']),EnvConfig(**new['environment'])
    if x.max_steps!=80 or y.max_steps!=16 or replace(y,max_steps=80)!=x or old['ppo']!=new['ppo']:
        raise ValueError('Runs differ in more than episode length or expected setup')
    left=a/'gap_h15_eval'
    right=b/'gap_final_eval'
    reports=[json.loads((p/'metrics.json').read_text(encoding='utf8')) for p in (left,right)]
    for key in ('evaluation_seed','episodes','horizon','scenario'):
        if reports[0][key]!=reports[1][key]:
            raise ValueError(f'Evaluation mismatch: {key}')
    u,v=[np.load(p/'episodes.npz') for p in (left,right)]
    lines=['# Частота учебных ситуаций: seed 42','',
           'Одна модель на условие: длина обучения 80 или 16 ходов. '
           'Обе оцениваются 15 ходов, 512 эпизодов, seed 1729. '
           'Интервалы бутстрэпа относятся к парным индексам эпизодов фиксированных моделей, '
           'а не к независимым обучениям. При отсутствии бинарных несовпадений '
           'применяется консервативная точная биномиальная граница.','',
           '| Режим | Показатель | 80 ходов | 16 ходов | 16 − 80 [95% ДИ] |',
           '| --- | --- | ---: | ---: | ---: |']
    for mode in ('normal','muted','swapped'):
        for metric,label in (('initial_patch_eaten','Исходная грядка'),('listener_starved','Голодная смерть')):
            key=f'{mode}.{metric}'
            mean,lo,hi=episode_delta(v[key],u[key])
            lines.append(f'| {mode} | {label} | {u[key].mean():.3f} | {v[key].mean():.3f} | {mean:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines += ['', 'Более короткий эпизод меняет постановку и плотность обучения; '
              'он не доказывает перенос в исходный мир. Содержательность проверяйте '
              'по normal − swapped и `first_packet_eval.json`, а перенос — по `rotated_holdout`.', '']
    target=ROOT/'runs/prey_gap_short_comparison.md'
    with target.open('x',encoding='utf8') as out:
        out.write('\n'.join(lines))
    print(target,flush=True)


if __name__=='__main__':
    main()
