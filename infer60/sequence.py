"""Reproducible, resumable per-device sequence with three explicit release points.

The controller supplies each committed digest. No program opens any labels
before a successful prediction inventory verification. The auxiliary old and
constructed worlds are deliberately isolated from that evaluation.
"""
from pathlib import Path
import fcntl
import os,sys,time
from .registry import (ACQ,CTRL,SOLVER,ORD,PRED,RED,OBS,ar,valid,snapshot,sealed,SLOTS)
from .stage import join


def node(f,folder,slot,root,*args):
    folder.mkdir(exist_ok=True,parents=True)
    log=folder/f"lane{slot}.log"
    lock=folder/f"lane{slot}.lock"
    with lock.open("a")as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        if log.exists()and f"end {slot}"in log.read_text().splitlines():return
        attempt=1
        target=folder/f"attempt{slot}_{attempt}.log"
        while target.exists():
            attempt+=1
            target=folder/f"attempt{slot}_{attempt}.log"
        import subprocess
        cmd=[sys.executable,"-Bu","-m","infer60."+f,folder.name,str(slot),str(root)]+list(map(str,args))
        print("dispatch",cmd,time.time(),flush=True)
        with target.open("xb")as out:
            rc=subprocess.call(cmd,cwd=root,stdout=out,stderr=subprocess.STDOUT)
        if rc!=0 or f"end {slot}" not in target.read_text().splitlines():
            print(target.read_text()[-1300:],flush=True)
            raise RuntimeError((cmd,rc))
        # Reserve this dispatcher for clean output roots. Never replace logs.
        if log.is_file():raise FileExistsError(str(log))
        os.link(target,log)


def launch(home,slot,task,commit):
    home=home.resolve()
    if slot not in SLOTS:raise ValueError(slot)
    if task=="fit":
        node("fit",home/CTRL,slot,home,"control")
        node("fit",home/SOLVER,slot,home,"main")
        node("train_policy",home/ACQ,slot,home,home/SOLVER)
    elif task=="probes":
        node("challenge",home/"proof60a",slot,home)
        for i in SLOTS:join(home/"proof60a",i)
        node("diagnostic",home/"analyticProof60a",slot,home,"analytic")
    elif task=="inspect":
        join(home/ACQ,slot)
        for i in SLOTS:join(home/"analyticProof60a",i)
        node("diagnostic",home/"audit60a",slot,home,"scores")
    elif task=="pilot":
        valid(home,commit)
        join(home/ACQ,slot)
        node("orders",home/ORD,slot,home,commit)
    elif task=="predict":
        from concurrent.futures import ThreadPoolExecutor
        snapshot(home,commit)
        with ThreadPoolExecutor(2)as pool:
            jobs=[pool.submit(node,"forecast",home/phase,slot,home,commit)
                  for phase in ("analytic60a",PRED)]
            for j in jobs:j.result()
    elif task=="score":
        sealed(home,commit)
        node("reduce",home/RED,slot,home,commit)
        for i in SLOTS:join(home/RED,i,timeout=3600)
        node("inference",home/"stats60a",slot,home,commit)
    else:raise ValueError(task)
    print("end",slot,flush=True)


if __name__=="__main__":
    folder,slot,root,task,*args=sys.argv[1:]
    launch(Path(root),int(slot),task,args[0]if args else None)
