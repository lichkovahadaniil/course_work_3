"""Summarize the fixed seed-42 prey experiments and episode uncertainty."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def episode_delta(a, b, max_abs_delta=None):
    """Paired percentile bootstrap; indices identify runs with common RNG setup."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid episode outcomes for paired comparison')
    delta = a - b
    if max_abs_delta is None and np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all():
        max_abs_delta=1.0
    if np.all(delta == 0) and max_abs_delta is not None:
        # No observed discordances: ordinary bootstrap collapses to [0, 0].
        # Bound the unobserved discordance probability by its exact one-sided
        # 95% binomial upper limit times the known bound on |A-B|.
        bound = max_abs_delta*(1.0 - 0.05 ** (1.0 / len(delta)))
        return 0.0, -bound, bound
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(delta), size=(20000, len(delta)))
    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    return float(delta.mean()), float(low), float(high)


def build():
    lines = ['# Движущиеся зайцы без волка', '',
             'Пилот: одно обучение на условие, seed обучения 42, оценка seed 1729, '
             '100 эпизодов по 600 шагов. Интервалы характеризуют разброс эпизодов '
             'при фиксированных весах, не разброс независимых обучений.', '']
    reports = {}
    for mode in ('open', 'muted'):
        path = ROOT / 'runs' / f'prey_{mode}_seed42' / 'evaluation' / 'metrics.json'
        if not path.exists():
            lines.append(f'- {mode}: оценка ещё не завершена.')
            continue
        data = json.loads(path.read_text(encoding='utf8'))
        reports[mode] = data
        lines += [f'## {mode}', '',
                  f"Обучение {data['checkpoint_world_steps']:,} шагов. "
                  f"[Исходные метрики]({path.relative_to(ROOT).as_posix()}).", '',
                  '| Режим оценки | Еда за эпизод | Голодные смерти | Совпавшие приглашения |',
                  '| --- | ---: | ---: | ---: |']
        for name, item in data['modes'].items():
            task = item['task']
            lines.append(f"| {name} | {task['food_eaten_per_episode']:.2f} | "
                         f"{task['hare_starvation']:.2f} | {task['matched_invites']:.2f} |")
        lines.append('')
    if 'open' in reports:
        data = reports['open']
        lines += ['## Различия исходов', '',
                  'Разность первого условия и второго, 95% процентильный бутстрэп '
                  'по 100 индексам эпизодов, 20 000 повторов. Режимы используют '
                  'одинаковую настройку генератора и начальные состояния; после '
                  'вмешательства траектории и потребление случайных чисел расходятся. '
                  'Для бинарного исхода без единого несовпадения вместо вырожденного '
                  'бутстрэпа применяется консервативная точная биномиальная граница.', '',
                  '| Сравнение | Показатель | Разность | 95% интервал |',
                  '| --- | --- | ---: | ---: |']
        comparisons = [(f'open normal − open {m}', data['episode_outcomes']['normal'],
                        data['episode_outcomes'][m]) for m in ('muted', 'shuffled', 'no_geometry')]
        if 'muted' in reports:
            other = reports['muted']
            for key in ('seed', 'episodes_per_mode', 'batch_size', 'max_episode_steps'):
                if data[key] != other[key]:
                    raise ValueError(f'Incompatible evaluation {key}')
            comparisons.append(('open normal − отдельно обученный muted normal',
                                data['episode_outcomes']['normal'], other['episode_outcomes']['normal']))
        for name, a, b in comparisons:
            for key, label in (('food_eaten', 'Еда'), ('hare_starvation', 'Голодные смерти')):
                mean, low, high = episode_delta(a[key], b[key])
                lines.append(f'| {name} | {label} | {mean:+.2f} | [{low:+.2f}; {high:+.2f}] |')
        lines += ['', 'Последнее сравнение относится к двум конкретным обученным моделям; '
                  'оно не позволяет оценить устойчивость между независимыми обучениями.', '',
                  '## Парные вмешательства в один пакет', '',
                  'Исходное действие минус действие при удалении пакета или замене 1↔2; '
                  'состояние и геометрия фиксированы. Интервалы из исходного отчёта '
                  'учитывают группировку по эпизодам. Для еды измерено достижение '
                  'той же грядки за 15 ходов.', '',
                  '| Исходный символ | Событий | Вмешательство | Сближение, п.п. [95% ДИ] | Еда, п.п. [95% ДИ] |',
                  '| --- | ---: | --- | ---: | ---: |']
        for symbol in (1, 2):
            entry = data['paired'][f'food.{symbol}.all']
            for action in ('deleted', 'swapped'):
                def fmt(metric):
                    x = entry[metric + '_' + action]
                    if not x:
                        return 'нет данных'
                    return f"{100*x['mean']:+.2f} [{100*x['ci95'][0]:+.2f}; {100*x['ci95'][1]:+.2f}]"
                lines.append(f"| {symbol} | {entry['count']} | {action} | {fmt('approach')} | {fmt('target_food15')} |")
        lines += ['', 'Совпавшее приглашение — условие награды, а не доказательство '
                  'причинной помощи. Замена символа имеет небольшой эффект на шаг; '
                  'сам по себе он не подтверждает полезное различение содержания. '
                  'Польза отдельного пакета для питания по этим интервалам не установлена.', '']
    (ROOT / 'PREY_RESULTS.md').write_text('\n'.join(lines), encoding='utf8')


if __name__ == '__main__':
    build()
