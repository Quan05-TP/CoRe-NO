"""BP-only validation competitors. Sparse BP is the only query input."""
from pathlib import Path
import sys
from imagefit import run

if __name__=='__main__':
    dst,slot,pair,seed,seconds=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
    spec=pair.split(',')
    assert len(spec)==2 and slot in range(8)
    name,recipe=spec[slot//4].split('-')
    task=('sv','sm','rs','rm')[slot%4]
    run(dst,task,name,slot,seed,seconds=seconds,recipe=recipe)
