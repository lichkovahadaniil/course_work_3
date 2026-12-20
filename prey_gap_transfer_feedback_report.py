"""Compare matched symbolic initialization with and without sender incentive."""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
from config import EnvConfig
from prey_report import episode_delta

ROOT=Path(__file__).resolve().parent


def main():
    folders=[ROOT/'runs/prey_gap_transfer_seed42',ROOT/'runs/prey_gap_transfer_feedback_seed42']
    profiles=[json.loads((p/'profile.json').read_text(encoding='utf8')) for p in folders]
    a,b=[EnvConfig(**p['environment']) for p in profiles]
    if a.initial_help_feedback!=0 or b.initial_help_feedback!=2 or replace(b,initial_help_feedback=0)!=a:
        raise ValueError('Environment settings differ beyond the sender incentive')
    if profiles[0]['ppo']!=profiles[1]['ppo']:
        raise ValueError('PPO settings differ')
    first=[torch.load(p/'checkpoints/initial.pt',map_location='cpu',weights_only=True) for p in folders]
    if not all(torch.equal(t,first[1]['prey_model'][k]) for k,t in first[0]['prey_model'].items()):
        raise ValueError('Initial weights differ')
    paths=[p/'gap_final_eval' for p in folders]
    reports=[json.loads((p/'metrics.json').read_text(encoding='utf8')) for p in paths]
    for k in ('evaluation_seed','episodes','horizon','scenario'):
        if reports[0][k]!=reports[1][k]:
            raise ValueError(f'Evaluation mismatch: {k}')
    samples=[np.load(p/'episodes.npz') for p in paths]
    lines=['# Символьный перенос и стимул отправителю','',
           'Обе модели начаты с одинаковых весов символьной диагностики, seed обучения 42; '
           'одна получает дополнительный ролевой стимул ±2 за исход слушателя. '
           'Оценка на 512 эпизодах seed 1729. Интервалы отражают эпизоды '
           'фиксированных моделей и не оценивают разброс независимых обучений.','',
           '| Режим | Исход | Без стимула | Стимул ±2 | Разность [95% ДИ] |',
           '| --- | --- | ---: | ---: | ---: |']
    for mode in ('normal','muted','swapped','shuffled'):
        for metric,label in (('initial_patch_eaten','Исходная грядка'),('listener_starved','Голодная смерть')):
            key=f'{mode}.{metric}'
            mean,lo,hi=episode_delta(samples[1][key],samples[0][key])
            lines.append(f'| {mode} | {label} | {samples[0][key].mean():.3f} | {samples[1][key].mean():.3f} | {mean:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines+=['','Для модели со стимулом исходы отдельно по стороне еды записаны в '
            '`runs/prey_gap_transfer_feedback_seed42/gap_final_eval/metrics.json`; '
            'для модели без стимула — в `gap_side_eval` на отдельном seed оценки 1931. '
            'Действие одного пакета и проверка трёх новых поворотов сохранены отдельно. '
            'Стимул искусственно закреплён за ролями и не зависит от кода или отправки.', '']
    for s in samples: s.close()
    target=ROOT/'runs/prey_gap_transfer_feedback_comparison.md'
    with target.open('x',encoding='utf8') as out:
        out.write('\n'.join(lines))
    print(target)


if __name__=='__main__':
    main()
