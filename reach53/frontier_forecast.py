"""Use the same packet assembly for both independent evaluations."""
from pathlib import Path
import sys
from . import horizon_forecast as hf
from .frontier_data import PANELS,WINDOWS
from .frontier_train import TRAINED,reader
from .frontier_policy import POLICY,ORDERS

DESIGN=hf.Study(PANELS,WINDOWS,TRAINED,ORDERS,POLICY,reader)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    op=sys.argv[2]
    if op=="seal":
        hf.seal(dest,Path(sys.argv[3]),sys.argv[4],*map(Path,sys.argv[5:]),study=DESIGN)
    else:
        idx=int(sys.argv[3])
        opts=dest,idx,Path(sys.argv[4]),sys.argv[5],Path(sys.argv[6]),Path(sys.argv[7])
        if op=="reference":hf.linear(*opts,study=DESIGN)
        elif op=="reader":hf.run(*opts,tuple(map(Path,sys.argv[8:])),study=DESIGN)
        else:raise ValueError(op)
