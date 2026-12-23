"""Static data-independent partitions for one or eight identical devices."""
from pathlib import Path
from contextlib import contextmanager
import json,sys

def validate(slot,count):
    if count not in (1,8)or slot not in range(count):raise ValueError(("slot",slot,count))

def trial(slot,count,seedindex):
    # Each seed is always trained on one GPU, across methods and layouts.
    validate(slot,count)
    return seedindex%count==slot

def development(slot,count,i,j,arm):
    validate(slot,count)
    # Four pairs across eight GPUs. A method sees four distinct devices.
    return (2*(i*2+j)+arm%2)%count==slot

def allocation(path,count):
    from ..h21.select import dump
    validate(0,count)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.is_file():dump(path,dict(slots=count))
    if json.loads(path.read_bytes())!=dict(slots=count):raise ValueError("allocation drift")

@contextmanager
def exclusive(root,slot):
    # Locks live outside the sealed directory. OS closes them on failure.
    folder=root.parent/(root.name+".slots")
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/(str(slot)+".lock")).open("a+b") as handle:
        if sys.platform=="win32":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if sys.platform=="win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle,fcntl.LOCK_UN)
