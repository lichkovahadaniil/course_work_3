"""Graphical startup diagnostics. All installation and cache writes stay local."""
from pathlib import Path
import importlib.util
import os
import runpy
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox,ttk

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
TMP=ROOT/'.tmp'
TMP.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'.deps'))
os.environ.update(PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'.deps'))),
                  PYTHONUTF8='1',TEMP=str(TMP),TMP=str(TMP),
                  PIP_CACHE_DIR=str(TMP/'pip'),MPLCONFIGDIR=str(TMP/'matplotlib'),
                  CUDA_CACHE_PATH=str(TMP/'cuda'))


def start():
    required=dict(torch='torch',numpy='numpy',sklearn='scikit-learn',PIL='Pillow',
                  pygame='pygame',imageio_ffmpeg='imageio-ffmpeg',matplotlib='matplotlib')
    missing=[package for module,package in required.items() if importlib.util.find_spec(module) is None]
    if not missing:
        runpy.run_path(str(ROOT/'lab.pyw'),run_name='__main__')
        return
    root=tk.Tk()
    root.withdraw()
    if not messagebox.askyesno('Зависимости',
        'Не найдены пакеты '+', '.join(missing)+'.\nУстановить их в папку проекта .deps?'
        + ('\nДля RTX 3060 будет установлена сборка PyTorch 2.9.1 с CUDA 12.8.' if 'torch' in missing else '')):
        root.destroy()
        return
    root.deiconify()
    root.title('Установка локальных пакетов')
    ttk.Label(root,text=f'Установка в {ROOT / ".deps"}. Журнал — .tmp/install.log.',padding=20).pack()
    progress=ttk.Progressbar(root,mode='indeterminate',length=460)
    progress.pack(padx=20,pady=20)
    progress.start()
    result=[]
    def install():
        commands=[]
        base=[sys.executable,'-m','pip','install','--target',str(ROOT/'.deps'),
              '--no-warn-script-location']
        if 'torch' in missing:
            commands.append(base+['torch==2.9.1+cu128','--index-url','https://download.pytorch.org/whl/cu128'])
        other=[p for p in missing if p!='torch']
        if other:
            commands.append(base+other)
        try:
            with (TMP/'install.log').open('wb') as log:
                for command in commands:
                    proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    if proc.returncode:
                        result.append(proc.returncode)
                        return
            result.append(0)
        except OSError as error:
            (TMP/'install.log').write_text(str(error),encoding='utf8')
            result.append(1)
    threading.Thread(target=install,daemon=True).start()
    def poll():
        if not result:
            root.after(300,poll)
            return
        if result[0]:
            messagebox.showerror('Ошибка установки','Подробности сохранены в .tmp/install.log')
        else:
            messagebox.showinfo('Готово','Пакеты установлены. Запустите Start.cmd ещё раз.')
        root.destroy()
    root.after(300,poll)
    root.mainloop()


if __name__=='__main__':
    try:
        start()
    except Exception:
        import traceback
        error=traceback.format_exc()
        (TMP/'startup.log').write_text(error,encoding='utf8')
        root=tk.Tk()
        root.withdraw()
        messagebox.showerror('Ошибка запуска',error[-800:]+'\nЖурнал — .tmp/startup.log')
        root.destroy()
