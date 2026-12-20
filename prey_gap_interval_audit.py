"""Recompute already saved paired binary outcomes with zero-discordance bounds."""
from pathlib import Path
import numpy as np

from prey_report import episode_delta
from prey_gap_packet_eval import packet_interval

ROOT=Path(__file__).resolve().parent


def main():
    names=('prey_gap_open_seed42','prey_gap_blind_nogeom_seed42',
           'prey_gap_urgent_seed42','prey_gap_urgent_anneal_seed42',
           'prey_gap_short_seed42','prey_gap_feedback_seed42')
    lines=['# Исправление вырожденных интервальных оценок','',
           'Ранее процентильный бутстрэп давал [0; 0], когда все наблюдённые парные '
           'бинарные разности равны нулю. Это не означает точного равенства в популяции. '
           'Здесь в таком случае показана консервативная точная 95% граница вероятности '
           'ненаблюдённого несовпадения: ±(1 − 0.05^(1/n)). В остальных случаях '
           'использован прежний парный бутстрэп. Интервалы относятся к эпизодам одной '
           'модели, а не независимым обучениям. Исходные данные и прежние отчёты сохранены.','',
           '| Модель | Сравнение | Разность долей находки | Исправленный 95% интервал |',
           '| --- | --- | ---: | ---: |']
    for name in names:
        path=ROOT/'runs'/name/'gap_final_eval/episodes.npz'
        with np.load(path) as data:
            for mode in ('muted','swapped','no_geometry'):
                mean,lo,hi=episode_delta(data['normal.initial_patch_eaten'],data[f'{mode}.initial_patch_eaten'])
                lines.append(f'| {name} | normal − {mode} | {mean:+.4f} | [{lo:+.4f}; {hi:+.4f}] |')
    lines += ['', '## Новые повороты', '',
              '| Модель | Normal − swapped: исходная грядка | Исправленный 95% интервал |',
              '| --- | ---: | ---: |']
    for name in ('prey_gap_urgent_seed42','prey_gap_urgent_anneal_seed42',
                 'prey_gap_short_seed42','prey_gap_feedback_seed42'):
        with np.load(ROOT/'runs'/name/'rotated_holdout/episodes.npz') as data:
            mean,lo,hi=episode_delta(data['normal.initial_patch_eaten'],data['swapped.initial_patch_eaten'])
            lines.append(f'| {name} | {mean:+.4f} | [{lo:+.4f}; {hi:+.4f}] |')
    lines += ['', '## Первый пакет: исходное минус замена', '',
              '| Модель | Эпизодов | Правильный шаг [95% ДИ] | Питание [95% ДИ] |',
              '| --- | ---: | ---: | ---: |']
    for name in names:
        folder=ROOT/'runs'/name/'gap_final_eval'
        path=folder/'first_packet_eval.npz'
        if not path.exists():
            path=folder/'first_packet_eval_with_samples.npz'
        with np.load(path) as data:
            ids=np.flatnonzero(data['eligible'])
            n=len(data['eligible'])
            def fmt(metric):
                delta=data[f'original.{metric}'][ids]-data[f'swapped.{metric}'][ids]
                value=packet_interval(delta,ids,n)
                if not value or value['ci95'] is None:
                    return 'недостаточно данных'
                return f"{value['mean']:+.4f} [{value['ci95'][0]:+.4f}; {value['ci95'][1]:+.4f}]"
            lines.append(f'| {name} | {len(ids)} | {fmt("correct_side_action_probability")} | {fmt("target_food")} |')
    (ROOT/'runs/prey_gap_corrected_intervals.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Saved corrected intervals')


if __name__=='__main__':
    main()
