"""Matched development run. The only changes are the method and its loss."""
from pathlib import Path
import sys
from .shell_fit import run,collect
from .polar import ALL,build,objective

if __name__=="__main__":
    a,b,c=sys.argv[1:]
    if b=="collect":collect(Path(a),ALL)
    else:run(Path(a),int(b),Path(c),ALL,build,objective,prior="gain55a")
