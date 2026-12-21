import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .base import ROOT
from .summarize import NAMES

COLORS = ['#636b74','#b5a287','#24827d','#c05a38','#103d65','#704f75']
STYLES = [':','--','-.','--','-',':']
LABELS = ['Молчание','Случайный','UCB1','Томпсон','Нейросеть','Оракул']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#bbc4ca','text.color':'#253747','axes.labelcolor':'#253747',
    'axes.titleweight':'bold','axes.titlepad':11,'axes.axisbelow':True})


def finish(fig, name, title, legend=False):
    fig.suptitle(title, fontsize=15, fontweight='bold', y=.98)
    if legend:
        fig.legend(loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(.5,.01))
    fig.tight_layout(rect=(0,.10 if legend else .015,1,.92),pad=1.5)
    fig.savefig(ROOT/'plots'/f'{name}.png',dpi=300,facecolor='white')
    plt.close(fig)


def plot(summary,curves,vocab):
    table = {(r['stage'],r['group'],r['strategy']):r for r in summary}

    def lines(ax,stage,group,key,legend=False):
        for i,n in enumerate(NAMES):
            rows = [r for r in curves if (r['stage'],r['group'],r['strategy'])==(stage,group,n)]
            x = np.arange(1,31)
            if n=='Neural':
                ax.fill_between(x,[r[key+'_lo'] for r in rows],[r[key+'_hi'] for r in rows],
                                color=COLORS[i],alpha=.24)
            ax.plot(x,[r[key] for r in rows],STYLES[i],color=COLORS[i],
                    lw=2.5 if n=='Neural' else 1.7,label=LABELS[i] if legend else None)
        ax.set(xlabel='Номер охоты',xticks=[1,3,8,15,22,30],xlim=(1,30))
        if key!='cum_Oracle':
            ax.set_ylim(-.035,1.04)
        ax.grid(alpha=.2)

    for key,file,title in [('capture','capture','Вероятность поимки'),
                           ('food','food_symbol','Вероятность выбора пищевого символа')]:
        fig,axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
        for i,g in enumerate(['familiar','novel']):
            lines(axes[i],'s1',g,key,i==0)
            axes[i].set_title(['Знакомые словари','Незнакомые словари'][i])
        axes[0].set_ylabel('Доля серий')
        finish(fig,'stage1_'+file+'_vs_hunt',title+' при V = 2',True)

    fig,axes = plt.subplots(2,3,figsize=(13,8),sharey='row')
    for i,v in enumerate((2,4,8)):
        axes[0,i].set_title(f'V = {v}')
        for j,key in enumerate(('attraction','cum_Oracle')):
            lines(axes[j,i],f'v{v}','all',key,i+j==0)
    axes[0,0].set_ylabel('Выбор символа оракула, доля')
    axes[1,0].set_ylabel('Отставание в поимках, сумма')
    finish(fig,'stage2_adaptation_by_vocab','Освоение приманки и накопленное отставание от оракула',True)

    for first in (True,False):
        groups = [('s1','familiar'),('s1','novel')] if first else [(f'v{i}','all') for i in (2,4,8)]
        labels = ['Знакомые','Незнакомые'] if first else ['V = 2','V = 4','V = 8']
        fig,axes = plt.subplots(1,2,figsize=(12,5.5),sharey=True)
        for j,ref in enumerate(('Silent','Random')):
            ax = axes[j]
            key = 'caught_'+ref
            for i,n in enumerate(NAMES):
                rows = [table[a,b,n] for a,b in groups]
                means = np.array([r[key] for r in rows])
                error = [r[key+'_hi']-r[key] for r in rows] if n=='Neural' else None
                ax.bar(np.arange(len(groups))+(i-2.5)*.132,means,.122,color=COLORS[i],
                       yerr=error,capsize=4,label=LABELS[i] if j==0 else None)
            ax.set_xticks(range(len(groups)),labels)
            ax.set_title(['Относительно молчания','Относительно случайного сигнала'][j])
            ax.axhline(0,color='#425363',lw=.9)
            ax.grid(axis='y',alpha=.22)
        axes[0].set_ylabel('Дополнительные поимки за 300 ходов')
        finish(fig,'stage1_map_comparison' if first else 'stage2_map_by_vocab',
               'Карта 15 × 15  /  '+('Исходные словари' if first else 'Новые словари'),True)

    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for i,(keys,labels,title) in enumerate([
        (['active_H','active_within','active_I'],['H(M)','H(M | C)','I(C ; M)'],'Активные передачи, бит'),
        (['food_used','alarm_used','union'],['Пища','Опасность','Объединение'],'Символы с долей выше 5%')]):
        ax = axes[0,i]
        for j,key in enumerate(keys):
            ax.bar(np.arange(3)+(j-1)*.24,[np.mean([r[key] for r in vocab if r['V']==v])
                   for v in (2,4,8)],.23,label=labels[j],color=COLORS[[4,3,0][j]])
        ax.set_xticks(range(3),['V = 2','V = 4','V = 8'])
        ax.set_title(title)
        ax.legend(loc='upper left',ncol=3,frameon=False,fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.32)
        ax.grid(axis='y',alpha=.2)
    for i,c in enumerate(['food','alarm']):
        ax = axes[1,i]
        # Rank shares within each vocabulary before averaging across arbitrary IDs.
        for j,v in enumerate((2,4,8)):
            p = np.array([sorted([r[f'{c}_{m}'] for m in range(1,v+1)],reverse=True)
                          for r in vocab if r['V']==v and r[c+'_active_n']])
            if len(p):
                ax.bar(np.arange(1,v+1)+(j-1)*.25,p.mean(0),.24,
                       color=COLORS[[4,3,0][j]],label=f'V = {v}')
        ax.set(xticks=range(1,9),ylim=(0,1.05),xlabel='Ранг символа по частоте',ylabel='Доля активных передач')
        ax.set_title(['Пища','Опасность'][i])
        ax.legend(frameon=False)
        ax.grid(axis='y',alpha=.2)
    finish(fig,'stage2_vocab_metrics','Словари жертв на отложенных эпизодах')

