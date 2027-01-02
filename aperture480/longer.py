"""Supplementary exposure screen for the two slower public image controls."""
from imagefit import run
from pathlib import Path
import sys

if __name__=='__main__':
    slot=int(sys.argv[2])
    task='sv' if slot<4 else 'sm'
    name=['deep','naf','omni','unet'][slot%4]
    run(Path(sys.argv[1]),task,name,slot,37119,seconds=1500,recipe='mse')
