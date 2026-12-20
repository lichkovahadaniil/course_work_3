"""Summarize independent symbolic protocols and their intervention controls."""
import csv
import json
import os
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'.tmp/matplotlib')


def main():
    rows=[]
    for folder in sorted((ROOT/'runs').glob('symbolic_*')):
        if not folder.is_dir() or not (folder/'profile.json').exists():
            continue
        profile=json.loads((folder/'profile.json').read_text())
        c=profile['symbolic']
        data=list(csv.DictReader((folder/'training.csv').open(encoding='utf8')))
        if not data:
            continue
        row=dict(run=folder.name,task=c['task'],seed=c['seed'],geometry=c['geometry'],
                 anneal_entropy=profile.get('anneal_entropy',True),required=c.get('require_message',False),
                 steps=int(data[-1]['world_steps']),finished=False)
        result=folder/'evaluation_checked.json'
        if not result.exists():
            result=folder/'evaluation.json'
        if result.exists():
            report=json.loads(result.read_text())
            row.update(finished=True,passed=report['acceptance']['passed'])
            for mode in ('normal','muted','swapped','permuted','constant','shuffled'):
                row[mode]=report[mode]['success']
            row['mapping']=str(np.asarray(report['normal']['context_symbol_counts']).argmax(1).tolist())
            counts=np.asarray(report['normal']['context_symbol_counts'],dtype=float)
            joint=counts/counts.sum()
            independent=joint.sum(1,keepdims=True)*joint.sum(0,keepdims=True)
            supported=joint>0
            row['context_symbol_mi_bits']=float((joint[supported]*np.log2(joint[supported]/independent[supported])).sum())
            row['stochastic']=report.get('stochastic',{}).get('normal',{}).get('success')
            row['ood']=str({y:r['normal']['success'] for y,r in report.get('different_start_positions',{}).items()})
            stability=folder/'stability.jsonl'
            checks=[json.loads(line) for line in stability.read_text().splitlines()] if stability.exists() else []
            late=[x for x in checks if x['world_steps']>=.8*row['steps']]
            row['late_checks']=len(late)
            row['late_passed']=bool(late) and all(x['acceptance']['passed'] for x in late)
            row['mapping_stable']=bool(late) and all(str(np.asarray(x['normal']['context_symbol_counts']).argmax(1).tolist())==row['mapping'] for x in late)
        rows.append(row)
    names=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'runs/symbolic_summary.csv').open('w',newline='',encoding='utf-8-sig') as out:
        writer=csv.DictWriter(out,fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)
    text=['# Символический протокол — результаты','',
          'Нейросеть получает награды за результат взаимодействия. Соответствие номера сообщения безопасному участку заранее не задаётся. Все независимые seed первой стадии начинаются со случайных весов.','',
          '| Задача | Seed | Обязательный пакет | Шагов | Обычный | Тишина | Замена 1↔2 | Перемешивание | Критерий |',
          '| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for row in rows:
        if row['finished']:
            text.append(f"| {row['task']} | {row['seed']} | {row['required']} | {row['steps']:,} | {row['normal']:.1%} | {row['muted']:.1%} | {row['swapped']:.1%} | {row['shuffled']:.1%} | {'пройден' if row['passed'] else 'не пройден'} |")
        else:
            text.append(f"| {row['task']} | {row['seed']} | {row['required']} | {row['steps']:,} | обучение | | | | |")
    text+=['','Критерий требует ≥95% правильных решений, ≤60% без сообщения и после перемешивания и падение ≥25 процентных пунктов при замене активных кодов и перестановке всех кодов.','',
           'В контрольном варианте молчание разрешено. Он может научиться передавать двоичный факт через наличие звука, поэтому высокая успешность при отсутствии эффекта замены активных символов не принимается за нужное различение кодов.','']
    for r in rows:
        if r['finished']:
            text += [f"- {r['run']}. Коды для безопасного левого и правого участков {r['mapping']}. I(контекст; символ) {r['context_symbol_mi_bits']:.3f} бита. Стохастический выбор {r['stochastic']:.1%}. Другие стартовые клетки {r['ood']}. Поздних проверок {r['late_checks']}, стабильное соответствие {r['mapping_stable']}."]
    text+=['','Стадия maze использует веса choice того же seed и требует физического прохода по развилке. Сообщение приходит один раз. Роли и геометрия не раскрывают скрытый факт слушателю.','',
           'Три дополнительных контроля на seed 42 обучены с нуля по 20 млн шагов: грубое направление, точные координаты и постоянный коэффициент энтропии 0,02. Все прошли критерии. Координаты в обоих скрытых контекстах одинаковы и не заменяют символ. Постоянная энтропия сама по себе не блокирует освоение протокола. Это контрольные результаты этой постановки, влияние параметров в свободной экосистеме может отличаться.','',
           'Это результат для отдельной задачи с частной информацией. Перенос в свободную среду с голодом и волком должен проверяться отдельно. Словарь кодирует безопасную ветку. Значения «еда» и «опасность», синтаксис и обман здесь не заявляются.','']
    (ROOT/'SYMBOLIC_RESULTS.md').write_text('\n'.join(text),encoding='utf8')
    (ROOT/'runs/symbolic_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for r in rows:
        with (ROOT/'runs'/r['run']/'training.csv').open() as inp:
            values=list(csv.DictReader(inp))
        ax.plot([int(v['world_steps'])/1e6 for v in values],[float(v['success']) for v in values],
                label=f"{r['task']} {r['seed']} {'required' if r['required'] else 'silence'}",linewidth=1.)
    ax.axhline(.5,linestyle='--',color='gray',label='No private information')
    ax.set(xlabel='Млн шагов этапа',ylabel='Доля успешных взаимодействий',ylim=(0,1.05))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig(ROOT/'runs/symbolic_learning.png',dpi=160)
    plt.close(fig)
    print(ROOT/'SYMBOLIC_RESULTS.md')


if __name__=='__main__':
    main()
