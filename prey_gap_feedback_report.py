"""Compare the documented sender-outcome incentive against its zero control."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from config import EnvConfig
from prey_report import episode_delta

ROOT=Path(__file__).resolve().parent


def main():
    folders=[ROOT/'runs/prey_gap_short_seed42',ROOT/'runs/prey_gap_feedback_seed42']
    profiles=[json.loads((p/'profile.json').read_text(encoding='utf8')) for p in folders]
    a,b=[EnvConfig(**p['environment']) for p in profiles]
    if a.initial_help_feedback!=0 or b.initial_help_feedback!=2 or replace(b,initial_help_feedback=0)!=a:
        raise ValueError('Expected the sender incentive as the only environment change')
    if profiles[0]['ppo']!=profiles[1]['ppo']:
        raise ValueError('Base PPO settings differ')
    paths=[p/'gap_final_eval' for p in folders]
    reports=[json.loads((p/'metrics.json').read_text(encoding='utf8')) for p in paths]
    for key in ('evaluation_seed','episodes','horizon','scenario'):
        if reports[0][key]!=reports[1][key]:
            raise ValueError(f'Evaluation mismatch: {key}')
    u,v=[np.load(p/'episodes.npz') for p in paths]
    lines=['# Дополнительный стимул отправителю: seed 42','',
           'Одна модель на условие. В контрольной модели стимул 0, в другой отправитель '
           'один раз получает +2 за исходную еду слушателя или −2 за его голодную смерть. '
           'Это ролевое учебное упрощение, не зависящее от кода или факта сигнала. '
           'Оценка: seed 1729, 512 эпизодов, горизонт 15 ходов. Интервалы описывают '
           'эпизоды фиксированных моделей, а не независимые обучения.','',
           '| Режим | Исход | Стимул 0 | Стимул ±2 | ±2 − 0 [95% ДИ] |',
           '| --- | --- | ---: | ---: | ---: |']
    for mode in ('normal','muted','swapped'):
        for metric,label in (('initial_patch_eaten','Исходная грядка'),('listener_starved','Голодная смерть')):
            key=f'{mode}.{metric}'
            mean,lo,hi=episode_delta(v[key],u[key])
            lines.append(f'| {mode} | {label} | {u[key].mean():.3f} | {v[key].mean():.3f} | {mean:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines += ['', 'При отсутствии бинарных несовпадений применяется консервативная '
              'точная биномиальная граница. Содержание символа проверяется отдельными '
              'normal − swapped и `first_packet_eval.json`; перенос — `rotated_holdout`.', '']
    target=ROOT/'runs/prey_gap_feedback_comparison.md'
    with target.open('x',encoding='utf8') as out:
        out.write('\n'.join(lines))
    print(target,flush=True)


if __name__=='__main__':
    main()
