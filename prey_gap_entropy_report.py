"""Compare the two seed-42 urgent runs; uncertainty is only across episodes."""
import json
from pathlib import Path

import numpy as np

from config import EnvConfig
from prey_report import episode_delta

ROOT=Path(__file__).resolve().parent


def main():
    folders=[ROOT/'runs/prey_gap_urgent_seed42', ROOT/'runs/prey_gap_urgent_anneal_seed42']
    profiles=[json.loads((p/'profile.json').read_text(encoding='utf8')) for p in folders]
    if EnvConfig(**profiles[0]['environment']) != EnvConfig(**profiles[1]['environment']):
        raise ValueError('Environment settings differ')
    if profiles[0]['ppo'] != profiles[1]['ppo']:
        raise ValueError('Base PPO settings differ')
    reports=[json.loads((p/'gap_final_eval/metrics.json').read_text(encoding='utf8')) for p in folders]
    for key in ('evaluation_seed','episodes','horizon','scenario'):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f'Evaluation mismatch: {key}')
    a,b=[np.load(p/'gap_final_eval/episodes.npz') for p in folders]
    lines=['# Сравнение энтропии сообщений: seed 42','',
           'Одна модель на условие. Оценка на одних настройках RNG, seed 1729, '
           '512 эпизодов. 95% бутстрэп по парным индексам эпизодов; веса фиксированы. '
           'При отсутствии всех бинарных несовпадений применяется консервативная '
           'точная биномиальная граница. Интервалы не измеряют разброс независимых обучений.','',
           '| Режим | Показатель | Постоянная 0.02 | Снижение до 0.001 | Разность снижения и постоянной [95% ДИ] |',
           '| --- | --- | ---: | ---: | ---: |']
    for mode in ('normal','muted','swapped'):
        for metric,label in (('initial_patch_eaten','Исходная грядка'),('listener_starved','Голодная смерть')):
            key=f'{mode}.{metric}'
            mean,lo,hi=episode_delta(b[key],a[key])
            lines.append(f'| {mode} | {label} | {a[key].mean():.3f} | {b[key].mean():.3f} | {mean:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines += ['', '## Замена активного символа', '',
              '| Обучение | Normal − swapped: исходная грядка [95% ДИ] | Первый пакет: правильный шаг [95% ДИ] |',
              '| --- | ---: | ---: |']
    for label,folder,data in zip(('Постоянная','Снижение'),folders,reports):
        change=data['comparisons']['normal_minus_swapped']['initial_patch_eaten']
        packet=json.loads((folder/'gap_final_eval/first_packet_eval.json').read_text(encoding='utf8'))
        effect=packet['comparisons']['swapped']['correct_side_action_probability']
        def fmt(item):
            if not item:
                return 'нет данных'
            if 'ci95' in item:
                if item['ci95'] is None:
                    return f"{item['mean']:+.3f}, интервал недоступен"
                low,high=item['ci95']
            else:
                low,high=item['ci95_low'],item['ci95_high']
            return f"{item['mean']:+.3f} [{low:+.3f}; {high:+.3f}]"
        lines.append(f'| {label} | {fmt(change)} | {fmt(effect)} |')
    lines += ['', '## Три новых поворота', '',
              '| Обучение | Исходная грядка normal | Normal − swapped [95% ДИ] |',
              '| --- | ---: | ---: |']
    for label,folder in zip(('Постоянная','Снижение'),folders):
        hold=json.loads((folder/'rotated_holdout/metrics.json').read_text(encoding='utf8'))
        if not hold.get('rotated_holdout'):
            raise ValueError('Expected rotated holdout')
        effect=hold['comparisons']['normal_minus_swapped']['initial_patch_eaten']
        lines.append(f"| {label} | {hold['modes']['normal']['initial_patch_eaten']:.3f} | {fmt(effect)} |")
    lines += ['', 'Отдельно проверяйте normal − swapped и первый пакет в отчётах каждой модели. '
              'Положительная общая разница без этих вмешательств не доказывает содержание символов. '
              'Новые повороты записаны в каталогах rotated_holdout.', '']
    target=ROOT/'runs/prey_gap_entropy_comparison.md'
    with target.open('x',encoding='utf8') as out:
        out.write('\n'.join(lines))
    print(target,flush=True)


if __name__=='__main__':
    main()
