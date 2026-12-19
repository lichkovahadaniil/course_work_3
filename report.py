"""Build a readable research journal from completed evaluations and training CSV."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
os.environ['MPLCONFIGDIR']=str(ROOT/'.tmp/matplotlib')


def estimate(values):
    x=np.asarray(values,dtype=float)
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
    return dict(mean=mean,ci95=[mean-1.96*se,mean+1.96*se] if se is not None else None)


def difference(a,b):
    """Paired episode bootstrap of a fixed checkpoint, not training seeds."""
    x=np.asarray(a)-np.asarray(b)
    rng=np.random.default_rng(9271)
    means=x[rng.integers(len(x),size=(4000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),ci95=np.quantile(means,[.025,.975]).tolist(),episodes=len(x))


def fmt(result):
    if result is None:
        return 'нет данных'
    interval=result.get('ci95')
    if interval is None:
        return f"{result['mean']:+.3f}"
    return f"{result['mean']:+.3f} [{interval[0]:+.3f}, {interval[1]:+.3f}]"


def build():
    rows=[]
    details={}
    folders=sorted(RUNS.glob('v2_*_seed42'))
    for f in folders:
        profile=f/'profile.json'
        if not profile.exists():
            continue
        job=json.loads(profile.read_text(encoding='utf8'))
        with (f/'training.csv').open(encoding='utf8',newline='') as inp:
            training=list(csv.DictReader(inp))
        if not training:
            continue
        last=training[-1]
        values=[float(v) for row in training for v in row.values() if v]
        candidates=list(f.glob('eval*/metrics.json'))
        preferred=f/'eval_audit_v2/metrics.json'
        path=preferred if preferred.exists() else max(candidates,key=lambda p:p.stat().st_mtime) if candidates else None
        title=json.loads((f/'title.json').read_text(encoding='utf8')) if (f/'title.json').exists() else job['name']
        row=dict(run=f.name,name=title,steps=int(last['world_steps']),
                 stage=job['environment']['stage'],channel=job['environment']['channel_mode'],
                 cost=job['environment']['c_signal'],help_reward=job['environment']['help_reward'],
                 training_finite=bool(np.isfinite(values).all()),
                 speed=float(np.mean([float(x['world_steps_per_second']) for x in training[-10:]])))
        result={}
        if path:
            report=json.loads(path.read_text(encoding='utf8'))
            row.update(report=path.relative_to(ROOT).as_posix(),evaluation_version=report.get('evaluation_version',1))
            normal=report['modes']['normal']['task']
            row.update({k:normal[k] for k in ('catches_per_episode','food_eaten_per_episode','hare_starvation',
                       'wolf_starvation','matched_invites','prey_active_message_rate','predator_active_message_rate')})
            outcomes=report['episode_outcomes']
            comparisons={}
            for control in outcomes:
                if control=='normal':
                    continue
                comparisons[control]={key:difference(outcomes['normal'][key],outcomes[control][key])
                                      for key in ('catches','food_eaten')}
            result=dict(comparisons=comparisons,markers=report['normal_channel_markers'],outcomes=outcomes['normal'],
                        paired=report.get('paired',{}),hunger_adjusted=report.get('hunger_distance_adjusted',{}))
        rows.append(row)
        details[f.name]=result
    output=RUNS/'v2_research_summary.json'
    contrasts={}
    for mode in ('open','closed'):
        free=details.get(f'v2_joint_{mode}_0_seed42',{}).get('outcomes')
        paid=details.get(f'v2_joint_{mode}_0.02_seed42',{}).get('outcomes')
        if free and paid:
            contrasts[f'{mode}_paid_minus_free']={key:difference(paid[key],free[key])
                                                 for key in ('catches','food_eaten','prey_signal_rate','predator_signal_rate')}
    help2=details.get('v2_help2_seed42',{}).get('outcomes')
    help0=details.get('v2_help0_seed42',{}).get('outcomes')
    if help2 and help0:
        contrasts['help2_minus_help0']={key:difference(help2[key],help0[key])
                                       for key in ('catches','food_eaten','prey_signal_rate')}
    output.write_text(json.dumps(dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                                     training_seed=42,runs=rows,details=details,contrasts=contrasts),ensure_ascii=False,indent=2),encoding='utf8')
    names=list(dict.fromkeys(k for row in rows for k in row))
    with (RUNS/'v2_research_summary.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    text=['# Версия 2 — журнал исследования','',
          'Все приведённые результаты относятся к seed 42. Интервалы показывают неопределённость оценки фиксированных весов на эпизодах. Разброс независимых обучений ещё не измерен.','',
          'В мире 6 зайцев, 1 волк, 2 грядки, 600 шагов. Волк погибает после 20 неудачных ходов охоты. Три действия связи включают молчание.','',
          '| Условие | Шагов | Поимки | Еда | Голод зайцев | Голод волка | Сигналы зайцев / волка |',
          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    findings=[]
    listen=details.get('v2_listen_seed42',{}).get('comparisons',{}).get('no_listen',{})
    if listen:
        effect=listen['catches']
        findings.append('Подслушивание. Включение направления «заяц → волк» изменяет число поимок за эпизод на '
                        +fmt(effect)+'.')
    lure=details.get('v2_lure_seed42',{}).get('comparisons',{}).get('no_broadcast',{})
    if lure:
        effect=lure['catches']
        findings.append('Сигналы волка. Включение направления «волк → заяц» изменяет число поимок на '
                        +fmt(effect)+'. Интервал, содержащий ноль, не подтверждает пользу приманки.')
    known=[x for x in details.values() if x]
    if known and all(m['symbol'] is None for x in known for m in x['markers'].values()):
        findings.append('Смысл символов «еда» и «опасность» пока не установлен. Измеряется реакция на наличие пакета и координаты источника.')
    if findings:
        text[4:4]=[ *findings,'']
    for row in rows:
        if 'report' in row:
            text.append(f"| {row['name']} | {row['steps']:,} | {row['catches_per_episode']:.2f} | {row['food_eaten_per_episode']:.2f} | {row['hare_starvation']:.2f} | {row['wolf_starvation']:.2f} | {row['prey_active_message_rate']:.1%} / {row['predator_active_message_rate']:.1%} |")
        else:
            text.append(f"| {row['name']} | {row['steps']:,} | в процессе | | | | |")
    text+=['','Еда, поимки и голодные смерти приведены в среднем за эпизод. Совпавшие приглашения — события начисления бонуса, их причинную пользу оценивают отдельно.','']
    for row in rows:
        item=details[row['run']]
        if not item:
            continue
        text += [f"## {row['name']}",'',f"Протокол оценки v{row['evaluation_version']}. [Полные метрики]({row['report']}). Скорость последних обновлений {row['speed']:,.0f} шагов мира/с. Все записанные числа конечны — {row['training_finite']}.",'']
        for mode,metrics in item['comparisons'].items():
            text.append(f"- Normal минус {mode}. Поимки {fmt(metrics['catches'])}, еда {fmt(metrics['food_eaten'])}.")
        text+=['','Смысл активных символов по отложенным эпизодам.']
        for event,marker in item['markers'].items():
            symbol=marker['symbol']
            text.append(f"- {event} — "+(f'символ {symbol} прошёл порог различения.' if symbol is not None else 'значение не определено.'))
        text+=['','Парный эффект одного сообщения на вероятность шага к источнику. Единицы — процентные пункты.']
        for name,item2 in item['paired'].items():
            if name.endswith('.all') and item2['count']:
                value=item2.get('approach_deleted')
                swap=item2.get('approach_swapped')
                if value:
                    text.append(f"- {name}, n={item2['count']}. Удаление {100*value['mean']:+.2f}, замена символа {100*swap['mean']:+.2f}.")
        text+=['','Сравнение голода после сопоставления расстояния, видимости волка и числа других пакетов.']
        for key,value in item['hunger_adjusted'].items():
            if value['status']!='ok':
                text.append(f'- {key} — мало сопоставимых наблюдений во всех четырёх группах.')
            else:
                entries=[f"{g} {100*value[g]['effect']:+.2f}" for g in ('full','high','mid','low')]
                text.append(f"- {key} — "+', '.join(entries)+'.')
        text.append('')
    text+=['## Разности условий для фиксированных обученных весов','',
           'Интервалы относятся к оценочным эпизодам. Для устойчивого эффекта параметров обучения нужны независимые seed.','']
    for name,metrics in contrasts.items():
        text.append(f'- {name}. Поимки {fmt(metrics["catches"])}, еда {fmt(metrics["food_eaten"])}.')
        if 'prey_signal_rate' in metrics:
            value=metrics['prey_signal_rate']
            text.append(f'  Разность частоты сообщений зайцев {100*value["mean"]:+.2f} процентного пункта.')
    text+=['','## Границы вывода','',
          'Рост наград показывает освоение среды. Значение символа требует различий между активными символами. Реакция на координаты источника сама по себе этого не устанавливает.',
          '', 'Для подслушивания сравнивают normal с no_listen, для сигналов волка — с no_broadcast. Функциональная мимикрия требует определённого сигнала еды, ложного контекста и воспроизводимой выгоды охоты.',
          '', 'Группы голода являются наблюдаемыми состояниями. Сопоставление контекстов уменьшает различия состава, но не превращает голод в случайно назначенное воздействие.',
          '', 'Длительность охоты 20 ходов создаёт сильное давление голода. Это фиксированный пресет пилота. Продолжение на других seed и изменение баланса следует оформлять отдельными сериями.','']
    (ROOT/'RESULTS_V2.md').write_text('\n'.join(text),encoding='utf8')
    try:
        plot(rows,folders)
    except ImportError:
        pass
    print(output)


def plot(rows,folders):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    choices=[('prey_reward','Награда зайца за ход'),('catches_per_world_step','Поимки на мир за ход'),
             ('food_per_world_step','Еда на мир за ход'),('prey_active_msg_rate','Частота связи зайцев')]
    colors=plt.get_cmap('tab10')
    for i,folder in enumerate(folders):
        with (folder/'training.csv').open(encoding='utf8') as inp:
            training=list(csv.DictReader(inp))
        if not training:
            continue
        for ax,(key,title) in zip(axes.flat,choices):
            ax.plot([int(r['world_steps'])/1e6 for r in training],[float(r[key]) for r in training],
                    label=folder.name.replace('v2_','').replace('_seed42',''),color=colors(i%10),linewidth=1.2)
            ax.set(title=title,xlabel='Млн шагов этапа')
            ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7)
    figure.savefig(RUNS/'v2_learning_curves.png',dpi=160)
    plt.close(figure)


if __name__=='__main__':
    build()
