"""Controlled geometry and message-entropy ablations, trained from scratch."""
import subprocess
import sys
from pathlib import Path

for geometry,fixed in [('bearing',False),('exact',False),('none',True)]:
    name=f'symbolic_choice_{geometry}_'+('fixedentropy_' if fixed else '')+'control_seed42'
    folder=Path('runs')/name
    command=[sys.executable,'-B','-u','symbolic_train.py','--folder',str(folder),
             '--geometry',geometry,'--require-message','--seed','42',
             '--batch-size','1024','--steps','20000000']
    if fixed:
        command+=['--fixed-entropy']
    subprocess.run(command,check=True)
    subprocess.run([sys.executable,'-B','symbolic_report.py'],check=True)
