"""Second development screen. Full images on the author split."""
from imagefit import run
from pathlib import Path
import sys

if __name__=='__main__':
    slot=int(sys.argv[2])
    task='sv' if slot<4 else 'sm'
    name=['deep','band','unet','geom'][slot%4]
    run(Path(sys.argv[1]),task,name,slot,89103,seconds=930,recipe='relative')
