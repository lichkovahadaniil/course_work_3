"""Compare the same symbolic weights before and after unmasked prey training."""
import json
from pathlib import Path
import numpy as np
from prey_report import episode_delta

ROOT=Path(__file__).resolve().parent


def main():
    before=ROOT/'runs/symbolic_to_gap_initial_seed42'
    after=ROOT/'runs/prey_gap_transfer_seed42'
    a=json.loads((before/'metrics.json').read_text(encoding='utf8'))
    b=json.loads((after/'gap_final_eval/metrics.json').read_text(encoding='utf8'))
    for key in ('evaluation_seed','episodes','horizon','scenario'):
        if a[key]!=b[key]:
            raise ValueError(f'Evaluation mismatch: {key}')
    u=np.load(before/'episodes.npz')
    v=np.load(after/'gap_final_eval/episodes.npz')
    lines=['# Перенос символьных весов: seed 42','',
           'Начальные веса взяты из ранее обученной диагностики maze; новая среда использует '
           'обычную сеть без обязательной передачи или запрета движения. Сравниваются '
           'одна модель до и после дообучения, 512 эпизодов seed 1729, 15 ходов. '
           'Интервалы описывают эпизоды этих весов, не независимые обучения.','',
           '| Режим | Исход | До | После | После − до [95% ДИ] |',
           '| --- | --- | ---: | ---: | ---: |']
    for mode in ('normal','muted','swapped','shuffled'):
        for metric,label in (('initial_patch_eaten','Исходная грядка'),('listener_starved','Голодная смерть')):
            key=f'{mode}.{metric}'
            mean,lo,hi=episode_delta(v[key],u[key])
            lines.append(f'| {mode} | {label} | {u[key].mean():.3f} | {v[key].mean():.3f} | {mean:+.3f} [{lo:+.3f}; {hi:+.3f}] |')
    lines += ['', 'Бинарные сравнения без наблюдённых несовпадений используют консервативную '
              'точную биномиальную границу. Значение символов необходимо отдельно оценивать '
              'по normal − swapped и вмешательству в первый пакет; улучшение питания само '
              'по себе не устанавливает причинную коммуникацию. Три новые ориентации '
              'проверяются в `rotated_holdout`.', '']
    target=ROOT/'runs/prey_gap_transfer_comparison.md'
    with target.open('x',encoding='utf8') as out:
        out.write('\n'.join(lines))
    print(target,flush=True)


if __name__=='__main__':
    main()
