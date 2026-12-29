"""Finish the expensive clock before the first 27-value release or diagnostic."""
import sys,time
from pathlib import Path
from .sequence import launch
from .registry import ar,ORD,SLOTS
from .stage import join


def launch_after_training(home,dest,slot,split):
    launch(home,slot,"pilot",split)
    print("choices_done",slot,time.time(),flush=True)
    # Save the lock as soon as all decisions are ready. The old-panel
    # replication can occupy the same GPU while the key is being published.
    if slot==0:
        for i in SLOTS:join(home/ORD,i)
        from .orders import lock
        lock(home,split)
    launch(home,slot,"inspect",None)
    print("finished_all",slot,time.time(),flush=True)


if __name__=="__main__":
    dest,slot,home,key=sys.argv[1:]
    launch_after_training(Path(home),Path(dest),int(slot),key)
