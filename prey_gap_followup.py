"""Wait for one specific Windows training process, then evaluate a complete run."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys

import torch


def wait_for_process(pid):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), 'Could not attach to training process')
    try:
        if kernel.WaitForSingleObject(handle, 0xffffffff) != 0:
            raise OSError(ctypes.get_last_error(), 'Waiting for process failed')
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--minimum-steps',type=int,default=10_000_000)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    folder = args.folder.resolve()
    if not folder.is_relative_to(root/'runs'):
        parser.error('Folder must be inside project runs')
    print(f'Waiting for training PID {args.pid}',flush=True)
    wait_for_process(args.pid)
    checkpoint = folder/'checkpoints/latest.pt'
    saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
    if saved['world_steps'] < args.minimum_steps:
        print(f"Training incomplete at {saved['world_steps']} steps; no evaluation started",flush=True)
        return
    output = folder/'gap_final_eval'
    subprocess.run([sys.executable,'-B','-u','prey_gap_eval.py',str(checkpoint),
                    '--output',str(output),'--episodes','512','--seed','1729','--device','cpu'],check=True,cwd=root)
    subprocess.run([sys.executable,'-B','-u','prey_gap_probe.py',str(checkpoint),
                    '--output',str(output/'sender_probe_templates.json')],check=True,cwd=root)
    subprocess.run([sys.executable,'-B','-u','prey_gap_leak_audit.py',str(checkpoint),
                    '--output',str(output/'physical_leak_audit.json')],check=True,cwd=root)
    subprocess.run([sys.executable,'-B','-u','prey_gap_packet_eval.py',str(checkpoint),
                    '--output',str(output/'first_packet_eval.json')],check=True,cwd=root)
    subprocess.run([sys.executable,'-B','-u','eval.py',str(checkpoint),
                    '--output',str(folder/'evaluation'),'--episodes','100','--batch-size','100',
                    '--seed','1729','--device','cpu'],check=True,cwd=root)
    report = json.loads((output/'metrics.json').read_text(encoding='utf8'))
    lines = ['# Скрытая сторона еды: seed 42', '',
             'Учебная постановка описана в INFORMATION_GAP.md. Одна модель, seed оценки 1729, '
             f"512 эпизодов, горизонт {report['horizon']} шагов. Интервалы отражают эпизоды, а не независимые обучения.", '',
             f"Обучение: {saved['world_steps']:,} шагов.", '',
             '| Режим | Доля нашедших исходную грядку до смерти | Доля голодных смертей |',
             '| --- | ---: | ---: |']
    if saved['env_config'].get('initial_help_feedback',0):
        lines.insert(4,f"Дополнительный исходный стимул отправителю: ±{saved['env_config']['initial_help_feedback']:g}; подробности в INFORMATION_GAP.md.\n")
    for mode,item in report['modes'].items():
        lines.append(f"| {mode} | {item['initial_patch_eaten']:.3f} | {item['listener_starved']:.3f} |")
    lines += ['', '| Сравнение | Разность долей нашедших еду | 95% ДИ |', '| --- | ---: | ---: |']
    for mode,values in report['comparisons'].items():
        x=values['initial_patch_eaten']
        lines.append(f"| {mode} | {x['mean']:+.3f} | [{x['ci95_low']:+.3f}; {x['ci95_high']:+.3f}] |")
    if saved['env_config'].get('message_geometry') == 'none':
        lines += ['', 'В этом опыте геометрия пакета отсутствует уже при обучении; '
                  'поэтому no_geometry и normal совпадают по определению и не являются независимым контролем.']
    lines += ['', 'Замена одновременно меняет входящие активные коды на протяжении всей '
              'оценки; геометрия пакетов сохраняется. Исходы и траектории могут расходиться. '
              'Эффект отдельных пакетов следует проверять отдельно; этот отчёт сам по себе '
              'не доказывает перенос протокола в исходную экосистему.', '',
              f"Подробные данные: {output.relative_to(root).as_posix()}/metrics.json и episodes.npz.", '']
    (folder/'GAP_RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print('Evaluation and report complete',flush=True)


if __name__ == '__main__':
    main()
