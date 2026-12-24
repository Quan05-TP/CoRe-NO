"""Serial per-card handoff. A failed development row never controls training."""
from contextlib import redirect_stdout, redirect_stderr
import os,sys,traceback
from pathlib import Path


def main(home,code,slot):
    from . import refill,trial
    trial.pinned(home,code)
    print("waiting",slot,code,"development",flush=True)
    with (home/f"retry{slot}.log").open("a",buffering=1)as out,redirect_stdout(out),redirect_stderr(out):
        try:
            refill.main(home,code,slot)
        except Exception:
            traceback.print_exc()
    print("handoff",slot,code,flush=True)
    os.execv(sys.executable,[sys.executable,"-Bu","-m","continuum25.trial",str(home),code,str(slot)])


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]))
