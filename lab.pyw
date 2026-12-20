"""Desktop experiment manager. All long-running actions run in child processes."""
from pathlib import Path
import sys, os, json, subprocess, csv, math
from datetime import datetime
from tkinter import ttk, messagebox, simpledialog
import tkinter as tk

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'.deps'))
os.environ["PYTHONPATH"]=os.pathsep.join([str(ROOT),str(ROOT/'.deps')])
os.environ["PYTHONUTF8"]="1"
TMP=ROOT/'.tmp'
TMP.mkdir(exist_ok=True)
os.environ.update(TMP=str(TMP),TEMP=str(TMP),CUDA_CACHE_PATH=str(TMP/'cuda'),
                  MPLCONFIGDIR=str(TMP/'matplotlib'))
from experiment import preset, label, validate_job, EnvConfig, PPOConfig
RUN = ROOT/'runs'
RUN.mkdir(exist_ok=True)
COLORS = ['#59e7ab','#ffc769','#74bcff','#e29dff','#ff937e']
BG, PANEL, WHITE = '#11241f','#1c362e','#eaf5e7'
FIELDS = {
'Мир':dict(grid_size='Сторона поля',n_prey='Зайцы',n_pred='Волки',n_food_patches='Грядки 2×2',max_steps='Ходов в эпизоде',prey_vision='Зрение зайца',pred_vision='Зрение волка',sound_radius='Слышимость',hp='Максимум HP',satiety='Сытость, ходов',damage='Урон × 10',increment='Прирост × 10',wolf_limit='Срок охоты'),
'Сигналы и награды':dict(channel_mode='Канал',message_geometry='Геометрия пакета',muted='Молчание',symbols='Символы с тишиной',c_signal='Цена сигнала',help_reward='За помощь',invite_radius='Радиус приглашения',invite_window='Срок приглашения',prey_food_reward='За морковь',prey_alive_reward='За выживание',prey_caught_penalty='За поимку зайцу',starvation='За голодную смерть',predator_catch_reward='За добычу волку',predator_step_reward='За шаг волку'),
'Обучение':dict(stage='Стадия',seed='Seed',device='Устройство',amp='BF16',batch_size='Миров',total_steps='Всего шагов',checkpoint_every='Сохранение, обновлений',max_seconds='Лимит секунд (опция)'),
'IPPO':dict(lr='Learning rate',gamma='Gamma',gae_lambda='GAE lambda',clip_eps='PPO clip',rollout_steps='Rollout',sequence_length='BPTT',ppo_epochs='Эпох',minibatches='Мини-батчей',ent_coef_move='Энтропия движения',ent_coef_msg='Энтропия сигнала',max_grad_norm='Норма градиента',value_coef='Вес критика',use_attention='Attention',hidden_size='Размер GRU'),
'Оценка и видео':dict(episodes='Эпизодов на режим',eval_seed='Seed оценки',support='Мин. частота, шт.',fps='Кадров/сек',stride='Шаг кадров',frames='Длина, ходов',extension='Формат')}
CHOICES = dict(stage=['chase','listen','lure','joint'],device=['cuda','cpu'],channel_mode=['closed','open'],message_geometry=['exact','bearing','none'],extension=['mp4','gif'])
EXTRA = dict(episodes=100,eval_seed=1729,support=30,fps=12,stride=2,frames=600,extension='mp4')
METRICS = dict(prey_reward='Награда зайцев',predator_reward='Награда волков',food_per_world_step='Еда',catches_per_world_step='Поимки',prey_starved='Голод зайцев',wolf_starved='Голод волков',help='Совпавшие приглашения',prey_active_msg_rate='Связь зайцев',predator_active_msg_rate='Связь волков',prey_loss='Loss зайцев',prey_msg_entropy='Энтропия связи')
METRICS['success']='Успешность символьной задачи'
METRICS['message_entropy_coefficient']='Коэффициент энтропии сообщений'


def stamp():
    return datetime.now().strftime('%Y%m%d_%H%M%S_%f')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def line(parent):
    f=ttk.Frame(parent)
    f.pack(fill='x',pady=4)
    return f


def button(row,text,fn):
    ttk.Button(row,text=text,command=fn).pack(side='left',padx=3)


def dropdown(parent,items,width=14):
    w=ttk.Combobox(parent,values=list(items),width=width,state='readonly')
    w.current(0)
    w.pack(side='left',padx=4)
    return w


class Lab:
    def __init__(self,root):
        self.root=root
        root.title('Волки и зайцы   /   Лаборатория коммуникации')
        root.geometry('1040x740')
        root.minsize(920,680)
        root.configure(bg=BG)
        root.report_callback_exception=lambda t,e,tb: messagebox.showerror('Проверьте параметры',str(e))
        root.protocol('WM_DELETE_WINDOW',self.close)
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('.',background=BG,foreground=WHITE,font=('Segoe UI',10))
        style.configure('TButton',background=PANEL,padding=(9,6),borderwidth=0)
        style.map('TButton',background=[('active','#346657')])
        style.configure('TNotebook.Tab',background=PANEL,padding=(10,5))
        style.map('TNotebook.Tab',background=[('selected','#286554')])
        for item in ('TEntry','TCombobox'):
            style.configure(item,foreground='#11241f',fieldbackground=WHITE)
            style.map(item,foreground=[('readonly','#11241f')],fieldbackground=[('readonly',WHITE)])
        self.proc=None
        self.viewers=[]
        self.queue=[]
        self.folder=None
        self.observed=None
        self.logs=[]
        self.fields={}
        main=ttk.Frame(root,padding=14)
        main.pack(fill='both',expand=True)
        top=line(main)
        ttk.Label(top,text='ВОЛКИ  &  ЗАЙЦЫ',foreground=COLORS[0],font=('Consolas',20,'bold')).pack(side='left')
        self.device=ttk.Label(top,text='Проверка оборудования…')
        self.device.pack(side='right')
        self.tabs=ttk.Notebook(main)
        self.tabs.pack(fill='both',expand=True,pady=6)
        catalog,settings,monitor=[ttk.Frame(self.tabs,padding=12) for _ in range(3)]
        for f,name in zip((catalog,settings,monitor),('Модели и просмотр','Настройки и обучение','История и сравнение')):
            self.tabs.add(f,text=name)
        row=line(catalog)
        button(row,'Обновить',self.refresh)
        self.weights=dropdown(row,['latest','mid','initial'])
        self.weights.bind('<<ComboboxSelected>>',lambda e:self.describe())
        self.mode=dropdown(row,['как обучали','open','closed','muted','shuffled'])
        self.include_archives=tk.BooleanVar(value=False)
        ttk.Checkbutton(row,text='Архив',variable=self.include_archives,command=self.refresh).pack(side='left')
        button(row,'Смотреть',self.watch)
        button(row,'Оценить',self.evaluate)
        button(row,'Экспорт видео',self.video)
        button(row,'Папка',lambda:os.startfile(self.selected()))
        self.listbox=tk.Listbox(catalog,bg=PANEL,fg=WHITE,selectbackground='#32775a',font=('Segoe UI',11),
                                selectmode='extended',exportselection=False,bd=0,height=10)
        self.listbox.pack(fill='both',expand=True)
        self.listbox.bind('<<ListboxSelect>>',lambda e:self.describe())
        self.listbox.bind('<Double-Button-1>',lambda e:self.watch())
        self.detail=ttk.Label(catalog,wraplength=930,justify='left')
        self.detail.pack(fill='x',pady=8)
        row=line(catalog)
        for name,fn in [('Сравнить выбранные',self.compare),('Скопировать настройки',self.duplicate),('Продолжить',self.resume),('Переименовать',self.rename),('Результаты',self.report),('В архив',self.archive)]:
            button(row,name,fn)
        ttk.Label(catalog,text='Ctrl + клик для сравнения. Щёлкните по зверю в симуляции, чтобы посмотреть его состояние.').pack(anchor='w')
        row=line(settings)
        ttk.Label(row,text='Имя опыта').pack(side='left')
        self.name=ttk.Entry(row,width=40)
        self.name.pack(side='left',padx=5)
        self.profile=dropdown(row,['По умолчанию'],20)
        button(row,'Загрузить',self.restore)
        button(row,'Сохранить профиль',self.store)
        self.profiles=RUN/'profiles.json'
        self.presets=load(self.profiles) if self.profiles.exists() else {}
        self.profile['values']=['По умолчанию',*self.presets]
        pages=ttk.Notebook(settings)
        pages.pack(fill='both',expand=True,pady=6)
        for title,fields in FIELDS.items():
            page=ttk.Frame(pages,padding=14)
            pages.add(page,text=title)
            for i,(k,caption) in enumerate(fields.items()):
                y,x=i%8,2*(i//8)
                ttk.Label(page,text=caption).grid(row=y,column=x,sticky='w',padx=8,pady=6)
                var=tk.StringVar()
                self.fields[k]=var
                if k in CHOICES or k in ('amp','muted','use_attention'):
                    item=ttk.Combobox(page,textvariable=var,values=CHOICES.get(k,('True','False')),state='readonly',width=16)
                else:
                    item=ttk.Entry(page,textvariable=var,width=18)
                item.grid(row=y,column=x+1,padx=(6,30))
        self.restore()
        pages.select(2)
        ttk.Label(settings,text='chase — фиксированный волк     listen — волк слушает     lure — волк говорит     joint — оба вида учатся').pack(anchor='w')
        ttk.Label(settings,text='Кнопки зайцев: шаги, миры, seed, зрение зайца, молчание, геометрия и настройки ниже; прочие параметры фиксированы.',wraplength=980).pack(anchor='w')
        self.warm=tk.BooleanVar()
        ttk.Checkbutton(settings,text='Начать с выбранных весов из каталога (обязательно для listen / lure)',variable=self.warm).pack(anchor='w')
        self.prey_anneal=tk.BooleanVar(value=False)
        ttk.Checkbutton(settings,text='Зайцы: снижать энтропию сообщений с 0.02 до 0.001',variable=self.prey_anneal).pack(anchor='w')
        horizon_row=line(settings)
        ttk.Label(horizon_row,text='Учебный эпизод зайцев, ходов').pack(side='left')
        self.prey_horizon=tk.StringVar(value='80')
        ttk.Entry(horizon_row,textvariable=self.prey_horizon,width=8).pack(side='left',padx=6)
        ttk.Label(horizon_row,text='Награда/штраф отправителю за исход').pack(side='left',padx=(16,0))
        self.prey_feedback=tk.StringVar(value='0')
        ttk.Entry(horizon_row,textvariable=self.prey_feedback,width=8).pack(side='left',padx=6)
        row=line(settings)
        button(row,'Обучить',self.launch)
        button(row,'Зайцы без волка',self.prey_launch)
        button(row,'Скрытая еда',lambda:self.prey_launch('information_gap'))
        button(row,'Скрытая еда · изоляция',lambda:self.prey_launch('information_gap_blind'))
        button(row,'Символьный протокол',self.symbolic_launch)
        row=line(settings)
        button(row,'Изоляция · без поворота',lambda:self.prey_launch('information_gap_blind_fixed'))
        row=line(settings)
        button(row,'Изоляция · срочный голод',lambda:self.prey_launch('information_gap_blind_fixed_urgent'))
        button(row,'Серия +2 и 0',lambda:self.launch(True))
        button(row,'Проверка памяти • 1 обновление',lambda:self.launch(check=True))
        button(row,'Серия канал × цена',lambda:self.launch(matrix=True))
        row=line(monitor)
        self.measure=dropdown(row,METRICS.values(),25)
        self.measure.bind('<<ComboboxSelected>>',lambda e:self.plot())
        button(row,'Пауза',lambda:self.control('pause'))
        button(row,'Продолжить',lambda:self.control('continue'))
        button(row,'Остановить и сохранить',lambda:self.control('stop'))
        button(row,'Очистить очередь',self.queue.clear)
        button(row,'Текущий прогон',self.follow_active)
        self.chart=tk.Canvas(monitor,bg=PANEL,highlightthickness=0,height=300)
        self.chart.pack(fill='both',expand=True,pady=6)
        self.summary=ttk.Label(monitor,wraplength=940)
        self.summary.pack(fill='x')
        self.progress=ttk.Progressbar(main,maximum=100)
        self.progress.pack(fill='x')
        self.status=ttk.Label(main,text='Готово',wraplength=960)
        self.status.pack(fill='x',pady=4)
        self.refresh()
        self.hardware()
        self.poll()

    def hardware(self):
        import torch
        from hardware import gpu_memory_mib,ram_mib
        cuda=torch.cuda.is_available()
        text='CPU'
        if cuda:
            text=torch.cuda.get_device_name()+'   •   CUDA   •   BF16 '+('✓' if torch.cuda.is_bf16_supported() else '×')
            usage=gpu_memory_mib()
            if usage:
                text+=f'   GPU {usage[0]/1024:.1f}/{usage[1]/1024:.0f} ГиБ'
        memory=ram_mib()
        if memory:
            text+=f'   RAM свободно {memory[1]/1024:.1f} ГиБ'
        self.device.configure(text=text)

    def restore(self):
        job=self.presets.get(self.profile.get(),preset())
        data={**job['environment'],**job['ppo'],**job,**EXTRA,**job.get('extra',{})}
        data.setdefault('message_geometry','exact')
        for k,v in self.fields.items():
            v.set('' if data[k] is None else str(data[k]))
        self.name.delete(0,'end')
        self.name.insert(0,job['name'])

    def store(self):
        name=simpledialog.askstring('Профиль','Название профиля')
        if name and name!='По умолчанию':
            self.presets[name]=dict(self.job(),extra=self.options())
            save(self.profiles,self.presets)
            self.profile['values']=['По умолчанию',*self.presets]
            self.profile.set(name)

    def options(self):
        result={k:type(v)(self.fields[k].get()) for k,v in EXTRA.items()}
        if result['episodes']<2 or result['support']<1 or result['stride']<1 or result['frames']<1 or not 1<=result['fps']<=60:
            raise ValueError('Нужно минимум 2 эпизода, положительные длины и частота от 1 до 60 FPS')
        return result

    def job(self):
        j=preset()
        for group in (j,j['environment'],j['ppo']):
            for k,v in group.items():
                if k not in self.fields:
                    continue
                raw=self.fields[k].get()
                if v is None:
                    group[k]=float(raw) if raw else None
                elif type(v)==bool:
                    group[k]=raw=='True'
                else:
                    group[k]=type(v)(raw)
                if isinstance(group[k],float) and not math.isfinite(group[k]):
                    raise ValueError(k)
        j['name']=self.name.get().strip()
        e=j['environment']
        e['max_messages']=e['n_pred']+e['n_prey']-1
        if self.warm.get():
            j['source']=str(self.checkpoint())
        EnvConfig(**e)
        PPOConfig(**j['ppo'])
        if e['device']=='cpu' and j['amp']:
            raise ValueError('Для CPU отключите BF16')
        if e['stage'] in ('listen','lure') and (not j['source'] or e['channel_mode']!='open'):
            raise ValueError('Выберите исходные веса и открытый канал')
        validate_job(j)
        return j


    def refresh(self):
        selection=self.listbox.curselection()
        old=self.paths[selection[0]] if selection and selection[0]<len(self.paths) else None
        self.paths=sorted({p.parent.parent for p in RUN.glob('*/checkpoints/*.pt') if p.name in ('initial.pt','latest.pt')},
                          key=lambda f:f.stat().st_mtime,reverse=True)
        if self.include_archives.get():
            self.paths+=sorted((p.parent.parent for p in ROOT.glob('archives/*/runs/*/checkpoints/initial.pt')),
                               key=lambda f:f.name)
        self.listbox.delete(0,'end')
        for f in self.paths:
            title=load(f/'profile.json')['name'] if (f/'profile.json').exists() else f.name
            title=load(f/'title.json') if (f/'title.json').exists() else title
            self.listbox.insert('end','  '+title)
        self.listbox.insert('end','  Случайные агенты • версия 2')
        self.listbox.selection_set(self.paths.index(old) if old in self.paths else 0)
        self.describe()

    def selected(self):
        selection=self.listbox.curselection()
        if not selection or selection[0]>=len(self.paths):
            raise ValueError('Выберите обученную модель')
        return self.paths[selection[0]]

    def rename(self):
        path=self.selected()
        title=simpledialog.askstring('Модель','Новое название')
        if title:
            save(path/'title.json',title)
            self.refresh()

    def archive(self):
        from archive_runs import archive_runs
        folders=[self.paths[i] for i in self.listbox.curselection() if i<len(self.paths)]
        if not folders:
            raise ValueError('Выберите готовые прогоны')
        name=simpledialog.askstring('Архив моделей','Название архива',initialvalue='completed')
        if name:
            archive_runs(folders,name)
            self.refresh()

    def checkpoint(self):
        path=self.selected()/'checkpoints'/(self.weights.get()+'.pt')
        if not path.exists():
            raise ValueError('Выбранный снимок недоступен. Попробуйте latest или initial.')
        return path

    def describe(self):
        import torch
        try:
            f=self.selected()
            path=self.checkpoint()
        except ValueError as exc:
            self.detail.configure(text=str(exc))
            return
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data.get('format_version')=='symbolic-v1':
            c=data['config']
            self.detail.configure(text=f"Символьный протокол · {c['task']} · {c['geometry']} · seed {c['seed']}\n"
                                  f"{data['world_steps']:,} шагов · частный факт доступен только отправителю")
            return
        if data.get('format_version')=='prey-only-v1':
            c=data['env_config']
            self.detail.configure(text=f"Движущиеся зайцы · голод · {'тишина' if c['muted'] else 'связь'}\n"
                                  f"{data['world_steps']:,} шагов · {c['n_prey']} зайцев · seed {c['seed']}")
            return
        e=EnvConfig(**data['env_config'])
        date=datetime.fromtimestamp(path.stat().st_mtime).strftime('%d.%m.%Y %H:%M')
        self.detail.configure(text=f"v{e.version}   •   {date}   •   {data['world_steps']:,} шагов   •   {e.n_prey} зайцев / {e.n_pred} волков   •   {e.max_steps} ходов\n{label(e)}\n{f.name}")

    def duplicate(self):
        f=self.selected()/'profile.json'
        if not f.exists():
            raise ValueError('Только профили v2')
        profile=load(f)
        if 'environment' not in profile or 'ppo' not in profile:
            raise ValueError('Для этого типа модели копирование настроек не поддерживается')
        self.presets['Копия']={**preset(),**profile}
        self.profile.set('Копия')
        self.restore()
        self.warm.set(False)
        if profile['environment'].get('n_pred')==0:
            self.prey_horizon.set(str(profile['environment']['max_steps']))
            self.prey_anneal.set((profile.get('entropy_schedule') or {}).get('final') is not None)
            self.prey_feedback.set(str(profile['environment'].get('initial_help_feedback',0)))
        self.tabs.select(1)

    def watch(self):
        import torch
        args=['viewer.py','--seed',str(self.options()['eval_seed'])]
        mode='open'
        if self.listbox.curselection()!=(len(self.paths),):
            cp=self.checkpoint()
            saved=torch.load(cp,map_location='cpu',weights_only=True)
            if saved.get('format_version')=='symbolic-v1':
                args=['symbolic_viewer.py',str(cp),'--mode',
                      self.mode.get() if self.mode.get() in ('muted','shuffled') else 'normal']
                self.start_viewer(args)
                return
            mode=saved['env_config']['channel_mode']
            args+=['--checkpoint',str(cp)]
        title=self.listbox.get(self.listbox.curselection()[0]).strip()
        args+=['--mode',mode if self.mode.current()==0 else self.mode.get(),'--name',title]
        self.start_viewer(args)

    def start_viewer(self,args):
        # Inference is CPU-only and can run alongside a CUDA training process.
        log=TMP/('viewer_'+stamp()+'.log')
        with log.open('wb') as output:
            proc=subprocess.Popen([sys.executable,'-B','-u',*args],stdout=output,
                                  stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.viewers.append((proc,log))

    def evaluate(self):
        f=self.selected()
        o=self.options()
        if (f/'profile.json').exists() and 'symbolic' in load(f/'profile.json'):
            self.enqueue(['symbolic_eval.py',str(self.checkpoint()),'--output',str(f/('evaluation_'+stamp()+'.json')),
                          '--trials',str(max(10000,o['episodes']*100))],None)
            return
        environment=(load(f/'profile.json').get('environment',{})
                     if (f/'profile.json').exists() else {})
        scenario=environment.get('scenario','')
        if scenario.startswith('information_gap'):
            self.enqueue(['prey_gap_eval.py',str(self.checkpoint()),'--output',str(f/('gap_eval_'+stamp())),
                          '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--device','cpu'],None)
            if not environment.get('muted',False):
                self.enqueue(['prey_gap_packet_eval.py',str(self.checkpoint()),'--output',str(f/('packet_eval_'+stamp()+'.json')),
                              '--seed',str(o['eval_seed']),'--episodes',str(o['episodes'])],None)
        if scenario in ('information_gap_blind_fixed','information_gap_blind_fixed_urgent'):
            self.enqueue(['prey_gap_eval.py',str(self.checkpoint()),'--output',str(f/('rotated_holdout_'+stamp())),
                          '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--device','cpu',
                          '--rotated-holdout'],None)
        if scenario == 'information_gap_blind_fixed_urgent':
            self.enqueue(['prey_gap_eval.py',str(self.checkpoint()),'--output',str(f/('shifted_holdout_'+stamp())),
                          '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--device','cpu',
                          '--shifted-holdout'],None)
            self.enqueue(['prey_gap_eval.py',str(self.checkpoint()),'--output',str(f/('visible_holdout_'+stamp())),
                          '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--device','cpu',
                          '--visible-holdout'],None)
            self.enqueue(['prey_gap_eval.py',str(self.checkpoint()),'--output',str(f/('food_vision_holdout_'+stamp())),
                          '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--device','cpu',
                          '--food-vision-holdout'],None)
        args=['eval.py',str(self.checkpoint()),'--output',str(f/('eval_'+stamp())),
              '--seed',str(o['eval_seed']),'--episodes',str(o['episodes']),'--batch-size',str(min(o['episodes'],128)),
              '--minimum-symbol-support',str(o['support']),'--device',self.fields['device'].get()]
        if self.mode.get() in ('open','closed'):
            args+=['--channel-mode',self.mode.get()]
        self.enqueue(args,None)

    def video(self):
        o=self.options()
        f=self.selected()/('video_'+stamp()+'.'+o['extension'])
        if 'symbolic' in load(self.selected()/'profile.json'):
            self.enqueue(['symbolic_render.py',str(self.checkpoint()),str(f),'--steps',str(o['frames']),
                          '--fps',str(o['fps']),'--mode',self.mode.get() if self.mode.get() in ('muted','shuffled') else 'normal'],None)
            return
        args=['render.py',str(self.checkpoint()),str(f),'--device','cpu','--seed',str(o['eval_seed']),
              '--steps',str(o['frames']),'--stride',str(o['stride']),'--fps',str(o['fps'])]
        if self.mode.current():
            args+=['--channel-mode' if self.mode.get() in ('open','closed') else '--intervention',self.mode.get()]
        self.enqueue(args,None)

    def resume(self):
        data=load(self.selected()/'profile.json')
        if 'symbolic' in data:
            import torch
            cp=self.checkpoint()
            saved=torch.load(cp,map_location='cpu',weights_only=True)
            if not saved.get('runtime'):
                raise ValueError('Этот ранний снимок содержит веса, но не полное состояние. Для нового дообучения включите начальные веса.')
            folder=RUN/('symbolic_'+stamp())
            args=['symbolic_train.py','--folder',str(folder),'--source',str(cp),'--resume',
                  '--steps',self.fields['total_steps'].get(),'--config-json',json.dumps(saved['config']),
                  '--ppo-json',json.dumps(saved['ppo_config'])]
            self.enqueue(args,folder)
            self.tabs.select(2)
            return
        if self.selected().name.startswith('prey_'):
            import torch
            checkpoint=self.checkpoint()
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if not saved.get('runtime'):
                raise ValueError('В этом раннем снимке нет полного состояния для продолжения')
            c=saved['env_config']
            folder=RUN/('prey_'+stamp())
            args=['prey_train.py','--folder',str(folder),'--batch',str(c['batch_size']),
                  '--steps',self.fields['total_steps'].get(),'--seed',str(c['seed']),
                  '--geometry',c.get('message_geometry','exact'),'--resume-from',str(checkpoint),
                  '--scenario',c.get('scenario','standard'),'--max-steps',str(c['max_steps']),
                  '--prey-vision',str(c['prey_vision'])]
            if c['muted']:
                args.append('--muted')
            schedule=saved.get('entropy_schedule') or {}
            if schedule.get('final') is not None:
                args+=['--message-entropy-final',str(schedule['final'])]
            if c.get('initial_help_feedback',0):
                args+=['--initial-help-feedback',str(c['initial_help_feedback'])]
            self.enqueue(args,folder)
            self.tabs.select(2)
            return
        data.update(resume=True,source=str(self.checkpoint()),total_steps=int(self.fields['total_steps'].get()),max_seconds=None)
        import torch
        saved=torch.load(data['source'],map_location='cpu',weights_only=True)
        if not saved.get('runtime') or data['total_steps']<=saved['world_steps']:
            raise ValueError('Выберите последние веса и увеличьте общее число шагов в настройках обучения')
        data['name']+=' · продолжение'
        self.schedule(data)

    def schedule(self,job):
        f=RUN/('v2_'+stamp())
        f.mkdir()
        save(f/'job.json',job)
        self.enqueue(['experiment.py',str(f)],f)
        self.tabs.select(2)

    def launch(self,series=False,check=False,matrix=False):
        j=self.job()
        e=j['environment']
        conditions=[(e['channel_mode'],e['c_signal'],e['help_reward'])]
        if series:
            conditions=[(e['channel_mode'],e['c_signal'],v) for v in (2.,0.)]
        if matrix:
            if e['stage']!='joint':
                raise ValueError('Для сравнения каналов выберите joint')
            conditions=[(mode,cost,e['help_reward']) for mode in ('closed','open') for cost in (0.,.02)]
        for mode,cost,bonus in conditions:
            e.update(channel_mode=mode,c_signal=cost,help_reward=bonus)
            if series or matrix:
                j['name']=label(EnvConfig(**e))
            if check:
                j.update(total_steps=1,name='Тест памяти · '+label(EnvConfig(**e)))
            self.schedule(j)

    def symbolic_launch(self):
        task=simpledialog.askstring('Символьный протокол','Этап choice (выбор) или maze (проход)?',initialvalue='choice')
        if task is None:
            return
        if task not in ('choice','maze'):
            raise ValueError('Укажите choice или maze')
        steps=int(self.fields['total_steps'].get())
        batch=int(self.fields['batch_size'].get())
        seed=int(self.fields['seed'].get())
        folder=RUN/('symbolic_'+stamp())
        args=['symbolic_train.py','--folder',str(folder),'--task',task,'--require-message',
              '--steps',str(steps),'--batch-size',str(batch),'--seed',str(seed),
              '--device',self.fields['device'].get()]
        defaults=PPOConfig()
        ppo={key:type(getattr(defaults,key))(self.fields[key].get()) for key in FIELDS['IPPO']
             if key not in ('hidden_size','use_attention')}
        ppo['use_attention']=True
        PPOConfig(**ppo)
        args+=['--ppo-json',json.dumps(ppo)]
        if self.warm.get():
            args+=['--source',str(self.checkpoint())]
        self.enqueue(args,folder)
        self.tabs.select(2)

    def prey_launch(self, scenario='standard'):
        from config import research
        batch=int(self.fields['batch_size'].get())
        steps=int(self.fields['total_steps'].get())
        seed=int(self.fields['seed'].get())
        if steps<1:
            raise ValueError('Число шагов должно быть положительным')
        if self.fields['device'].get()!='cuda':
            raise ValueError('Эта серия обучается на CUDA')
        research(batch_size=batch,n_pred=0,seed=seed)
        folder=RUN/('prey_'+stamp())
        args=['prey_train.py','--folder',str(folder),'--batch',str(batch),
              '--steps',str(steps),'--seed',str(seed),'--geometry',self.fields['message_geometry'].get(),
              '--prey-vision',self.fields['prey_vision'].get()]
        if scenario != 'standard':
            horizon=int(self.prey_horizon.get())
            if horizon < (8 if scenario.endswith('_urgent') else 3):
                raise ValueError('Учебный эпизод слишком короткий для выбранного сценария')
            args+=['--scenario',scenario,'--max-steps',str(horizon)]
        if self.prey_anneal.get():
            args+=['--message-entropy-final','0.001']
        feedback=float(self.prey_feedback.get())
        if not math.isfinite(feedback) or feedback<0 or (feedback and not scenario.endswith('_urgent')):
            raise ValueError('Награда/штраф отправителю доступны только для срочного сценария; число неотрицательно')
        if feedback:
            args+=['--initial-help-feedback',str(feedback)]
        if self.warm.get():
            args+=['--initialize-from',str(self.checkpoint())]
        if self.fields['muted'].get()=='True':
            args.append('--muted')
        self.enqueue(args,folder)
        self.tabs.select(2)

    def enqueue(self,args,folder):
        self.queue.append((args,folder))
        if not self.proc:
            self.next()

    def next(self):
        args,self.folder=self.queue.pop(0)
        self.log=(self.folder or TMP)/('process_'+stamp()+'.log')
        with self.log.open('wb') as output:
            self.proc=subprocess.Popen([sys.executable,'-B','-u',*args],stdout=output,
                                       stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.status.configure(text='Запущено   '+args[0])
        if self.folder:
            self.logs=[self.folder]
            self.progress['value']=0

    def control(self,action):
        target=self.folder if self.proc else self.observed
        if target:
            if action=='continue':
                (target/'pause').unlink(missing_ok=True)
            else:
                (target/action).touch()

    def follow_active(self):
        files=list(RUN.glob('*/training.csv'))
        if files:
            self.observed=max(files,key=lambda f:f.stat().st_mtime).parent
            self.logs=[self.observed]
            self.tabs.select(2)
            self.plot()

    def poll(self):
        try:
            for proc,log in self.viewers[:]:
                if proc.poll() is not None:
                    self.viewers.remove((proc,log))
                    if proc.returncode:
                        messagebox.showerror('Ошибка просмотра',log.read_text(encoding='utf8',errors='replace')[-900:])
            if self.proc and self.proc.poll() is not None:
                error=self.proc.returncode
                self.proc=None
                self.refresh()
                self.status.configure(text='Ошибка запуска' if error else 'Завершено • журнал '+self.log.name)
                if error:
                    messagebox.showerror('Ошибка',self.log.read_text(encoding='utf8',errors='replace')[-900:])
                if self.queue:
                    self.next()
            if self.proc and self.folder and (self.folder/'training.csv').exists():
                rows=self.plot()
                if rows:
                    last=rows[-1]
                    job_path=self.folder/'job.json'
                    budget=load(job_path if job_path.exists() else self.folder/'profile.json')['total_steps']
                    steps=int(last['world_steps'])
                    speed=float(last.get('world_steps_per_second') or steps/max(float(last['elapsed_seconds']),.001))
                    self.progress['value']=min(100,steps/budget*100)
                    state='Пауза' if (self.folder/'pause').exists() else 'Обучение'
                    self.status.configure(text=f"{state}   {steps:,} / {budget:,}   •   {speed:,.0f} шаг/с   •   ещё ~{max(0,budget-steps)/speed/60:.1f} мин   •   пик PyTorch {float(last.get('peak_allocated_cuda_mib') or 0):.0f} МиБ   •   очередь {len(self.queue)}")
            elif not self.proc and self.logs:
                rows=self.plot()
                if rows and self.observed:
                    last=rows[-1]
                    path=self.observed/'profile.json'
                    if path.exists():
                        budget=load(path)['total_steps']
                        self.progress['value']=min(100,100*int(last['world_steps'])/budget)
                    self.status.configure(text=f"{self.observed.name}   •   {int(last['world_steps']):,} шагов   •   {float(last['world_steps_per_second']):,.0f} шаг/с")
        finally:
            self.root.after(1800,self.poll)

    def compare(self):
        self.logs=[self.paths[i] for i in self.listbox.curselection() if i<len(self.paths)][:5]
        self.tabs.select(2)
        self.root.after(100,self.plot)

    def plot(self):
        key=list(METRICS)[self.measure.current()]
        canvas=self.chart
        canvas.delete('all')
        lines=[]
        rows=[]
        summary_row={}
        for f in self.logs:
            if (f/'training.csv').exists():
                with (f/'training.csv').open(encoding='utf8') as inp:
                    rows=[r for r in csv.DictReader(inp) if r.get('world_steps') and r.get(key)]
                if rows and key in rows[0]:
                    summary_row=rows[-1]
                    title=load(f/'profile.json')['name'] if (f/'profile.json').exists() else f.name
                    lines.append((title,[(float(r['world_steps']),float(r[key])) for r in rows]))
        if not lines:
            self.summary.configure(text='Нет значений для выбранной метрики')
            return rows
        vals=[v for _,points in lines for _,v in points]
        lo,hi=min(vals),max(vals)
        end=max(points[-1][0] for _,points in lines)
        w,h=canvas.winfo_width()-100,canvas.winfo_height()-145
        for i in range(5):
            y=15+i*h/4
            canvas.create_line(70,y,w+70,y,fill='#38624d')
            canvas.create_text(36,y,text=f'{hi-(hi-lo)*i/4:.4f}',fill=WHITE)
            canvas.create_text(70+w*i/4,h+32,text=f'{end*i/4/1e6:.2f}M',fill=WHITE)
        for i,(title,points) in enumerate(lines):
            coords=[(70+w*t/end,15+h*(hi-v)/max(hi-lo,1e-9)) for t,v in points]
            if len(coords)>1:
                canvas.create_line(*coords,fill=COLORS[i],width=2)
            canvas.create_text(70,h+55+i*18,anchor='w',text=f'{points[-1][1]:+.5f}    {title}',fill=COLORS[i])
        self.summary.configure(text='За последнее обновление   '+ '   ·   '.join(f'{v} {float(summary_row[k]):.4f}' for k,v in METRICS.items() if summary_row.get(k)))
        return rows

    def report(self):
        symbolic=self.selected()/'evaluation.json'
        if symbolic.exists():
            popup=tk.Toplevel(self.root)
            popup.title('Проверка символьного протокола')
            text=tk.Text(popup,width=90,height=30)
            text.pack(fill='both',expand=True)
            text.insert('end',json.dumps(load(symbolic),ensure_ascii=False,indent=2))
            text.configure(state='disabled')
            return
        files=list(self.selected().glob('eval*/metrics.json'))
        gap_files=list(self.selected().glob('gap*eval*/metrics.json'))
        packet_files=list(self.selected().glob('packet_eval_*.json'))
        packet_files+=list(self.selected().glob('gap*eval*/first_packet_eval.json'))
        holdout_files=list(self.selected().glob('rotated_holdout*/metrics.json'))
        shifted_files=list(self.selected().glob('shifted_holdout*/metrics.json'))
        visible_files=list(self.selected().glob('visible_holdout*/metrics.json'))
        food_files=list(self.selected().glob('food_vision_holdout*/metrics.json'))
        if not files and not gap_files and not packet_files and not holdout_files and not shifted_files and not visible_files and not food_files:
            raise ValueError('Сначала запустите оценку')
        popup=tk.Toplevel(self.root)
        popup.title('Результаты оценки')
        row=line(popup)
        if files:
            path=max(files,key=lambda x:x.stat().st_mtime)
            button(row,'Обычная оценка: файлы',lambda:os.startfile(path.parent))
        if gap_files:
            gap_path=max(gap_files,key=lambda x:x.stat().st_mtime)
            button(row,'Скрытая еда: файлы',lambda:os.startfile(gap_path.parent))
        if holdout_files:
            holdout_path=max(holdout_files,key=lambda x:x.stat().st_mtime)
            button(row,'Повороты: файлы',lambda:os.startfile(holdout_path.parent))
        if packet_files:
            packet_path=max(packet_files,key=lambda x:x.stat().st_mtime)
            button(row,'Один пакет: файлы',lambda:os.startfile(packet_path.parent))
        if shifted_files:
            shifted_path=max(shifted_files,key=lambda x:x.stat().st_mtime)
            button(row,'Сдвиг: файлы',lambda:os.startfile(shifted_path.parent))
        if visible_files:
            visible_path=max(visible_files,key=lambda x:x.stat().st_mtime)
            button(row,'Видимость: файлы',lambda:os.startfile(visible_path.parent))
        if food_files:
            food_path=max(food_files,key=lambda x:x.stat().st_mtime)
            button(row,'Еда видна: файлы',lambda:os.startfile(food_path.parent))
        view=tk.Text(popup,bg=PANEL,fg=WHITE,font=('Consolas',11),width=96,height=32)
        view.pack(fill='both',expand=True)
        if gap_files:
            gap=load(gap_path)
            profile_path=self.selected()/'profile.json'
            environment=load(profile_path).get('environment',{}) if profile_path.exists() else {}
            sample_path=gap_path.parent/'episodes.npz'
            sample_data=None
            if sample_path.exists():
                import numpy as np
                sample_data=np.load(sample_path)
            view.insert('end',f"СКРЫТАЯ ЕДА: {gap['episodes']} эпизодов, {gap['horizon']} ходов, seed {gap['evaluation_seed']}\n")
            for mode,item in gap['modes'].items():
                view.insert('end',f"{mode:16} исходная грядка {item['initial_patch_eaten']:.1%}   голод {item['listener_starved']:.1%}\n")
            for mode,item in gap['comparisons'].items():
                value=item['initial_patch_eaten']
                mean,low,high=value['mean'],value['ci95_low'],value['ci95_high']
                if sample_data is not None and mode.startswith('normal_minus_'):
                    from prey_report import episode_delta
                    other=mode.removeprefix('normal_minus_')
                    mean,low,high=episode_delta(sample_data['normal.initial_patch_eaten'],
                                                sample_data[f'{other}.initial_patch_eaten'])
                view.insert('end',f"{mode:25} {mean:+.1%}   95% ДИ [{low:+.1%}; {high:+.1%}]\n")
            for side,item in gap.get('by_initial_side',{}).items():
                view.insert('end',f"Сторона {side:>2} (n={item['episodes']}): " +
                            '  '.join(f"{mode} {value:.1%}" for mode,value in item['modes'].items())+'\n')
            if sample_data is not None:
                sample_data.close()
            if environment.get('message_geometry')=='none':
                view.insert('end','no_geometry совпадает с normal по условиям обучения.\n')
            if environment.get('initial_help_feedback',0):
                view.insert('end',f"Учебный стимул отправителю: ±{environment['initial_help_feedback']:g}.\n")
            view.insert('end','Интервалы относятся к эпизодам одной модели.\n\n')
        if holdout_files:
            holdout=load(holdout_path)
            view.insert('end',f"НОВЫЕ ПОВОРОТЫ: {holdout['episodes']} эпизодов\n")
            for mode,item in holdout['modes'].items():
                view.insert('end',f"{mode:16} исходная грядка {item['initial_patch_eaten']:.1%}   голод {item['listener_starved']:.1%}\n")
            view.insert('end','\n')
        if shifted_files:
            shifted=load(shifted_path)
            view.insert('end',f"НОВЫЕ ПОЛОЖЕНИЯ: {shifted['episodes']} эпизодов\n")
            for mode,item in shifted['modes'].items():
                view.insert('end',f"{mode:16} исходная грядка {item['initial_patch_eaten']:.1%}   голод {item['listener_starved']:.1%}\n")
            view.insert('end','\n')
        if visible_files:
            visible=load(visible_path)
            view.insert('end',f"СОРОДИЧИ ВИДИМЫ: {visible['episodes']} эпизодов\n")
            for mode,item in visible['modes'].items():
                view.insert('end',f"{mode:16} исходная грядка {item['initial_patch_eaten']:.1%}   голод {item['listener_starved']:.1%}\n")
            view.insert('end','Возможна подсказка движением других зайцев.\n\n')
        if food_files:
            food=load(food_path)
            view.insert('end',f"ПОЛНОЕ ЗРЕНИЕ ЕДЫ: {food['episodes']} эпизодов\n")
            for mode,item in food['modes'].items():
                view.insert('end',f"{mode:16} исходная грядка {item['initial_patch_eaten']:.1%}   голод {item['listener_starved']:.1%}\n")
            view.insert('end','Сообщения избыточны при прямой видимости еды.\n\n')
        if packet_files:
            packet=load(packet_path)
            packet_samples=packet_path.with_suffix('.npz')
            if not packet_samples.exists() and packet_path.name=='first_packet_eval.json':
                packet_samples=packet_path.with_name('first_packet_eval_with_samples.npz')
            packet_data=None
            if packet_samples.exists():
                import numpy as np
                packet_data=np.load(packet_samples)
            view.insert('end',f"ПЕРВЫЙ ПАКЕТ: подходящих эпизодов {packet['eligible']}; исходное минус вмешательство\n")
            for variant,items in packet['comparisons'].items():
                value=items['correct_side_action_probability']
                if packet_data is not None:
                    from prey_gap_packet_eval import packet_interval
                    ids=np.flatnonzero(packet_data['eligible'])
                    delta=packet_data['original.correct_side_action_probability'][ids]-packet_data[f'{variant}.correct_side_action_probability'][ids]
                    value=packet_interval(delta,ids,len(packet_data['eligible']))
                if value and value['ci95']:
                    view.insert('end',f"{variant:16} правильный шаг {value['mean']:+.2%}   95% ДИ [{value['ci95'][0]:+.2%}; {value['ci95'][1]:+.2%}]\n")
                food=items['target_food']
                if packet_data is not None:
                    delta=packet_data['original.target_food'][ids]-packet_data[f'{variant}.target_food'][ids]
                    food=packet_interval(delta,ids,len(packet_data['eligible']))
                if food and food['ci95']:
                    view.insert('end',f"{'':16} еда {food['mean']:+.2%}   95% ДИ [{food['ci95'][0]:+.2%}; {food['ci95'][1]:+.2%}]\n")
            if packet_data is not None:
                packet_data.close()
            view.insert('end','\n')
        if files:
            data=load(path)
            view.insert('end',f"{data['episodes_per_mode']} эпизодов на режим • {data['checkpoint_world_steps']:,} шагов\n")
            for mode,report in data['modes'].items():
                view.insert('end','\n'+mode.upper()+'\n')
                for metric,value in report['task'].items():
                    view.insert('end',f"{metric:40} {value}\n")
            view.insert('end','\nИзменение вероятности сближения при включении сообщения\n')
            for name,item in data.get('paired',{}).items():
                if item['count']:
                    view.insert('end',f"{name:38} {item['approach_deleted']['mean']:+.3%}   n={item['count']}\n")
        view.configure(state='disabled')

    def close(self):
        if self.proc or self.queue:
            messagebox.showinfo('Задача выполняется','Дождитесь завершения или остановите обучение с сохранением. Окно можно свернуть.')
            return
        self.root.destroy()


if __name__=='__main__':
    root=tk.Tk()
    try:
        Lab(root)
        root.mainloop()
    except Exception:
        import traceback
        (TMP/'startup.log').write_text(traceback.format_exc(),encoding='utf8')
        messagebox.showerror('Ошибка запуска',traceback.format_exc()[-600:])
