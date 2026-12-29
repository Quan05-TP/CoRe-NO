"""Per-device jobs for the reserved sequence. Wait for an exclusive slot."""
from pathlib import Path
import sys,time,fcntl
from reach53.evaluate import await_fit


def join(base,slot,timeout=39600):
    print("waiting",slot,str(base),time.time(),flush=True)
    await_fit(base/f"lane{slot}.log",slot,timeout=timeout)
    # Also wait for process teardown, CUDA allocator release and log closure.
    with (base/f"lane{slot}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
    print("released",slot,str(base),time.time(),flush=True)


def main(dest,slot,root,previous,task):
    join(root/previous,slot)
    if task=="reader":
        from .tests import verify
        from .fit import run,configure,check,CONTROL
        from .solver import PRIMARY,ARMS
        configure()
        for name in CONTROL:check(root/previous,slot,name)
        verify(PRIMARY,"cuda")
        run(root,dest,slot,ARMS)
    elif task=="policy":
        from .train_policy import run
        run(root,dest,slot,root/previous)
    elif task=="development":
        from .development import run
        run(root,dest,slot)
    else:
        raise ValueError(task)


if __name__=="__main__":
    folder,idx,home,base,kind=sys.argv[1:]
    main(Path(folder),int(idx),Path(home),base,kind)
