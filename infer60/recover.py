"""Finite retry of failed range reads. Never change a precommitted source ID."""
from pathlib import Path
import fcntl
import time, sys
from concurrent.futures import ThreadPoolExecutor
from . import data as d


def failed(line):
    for panel in d.PANELS:
        prefix=f"error ('{panel}', "
        if line.startswith(prefix):
            s=line[len(prefix):].split(")")[0]
            if s.isdigit() and int(s)<d.count(panel):return panel,int(s)


def run(root,slot):
    path=root/"collect60a"/f"lane{slot}.log"
    lock=path.with_suffix(".lock")
    assert path.exists() and lock.exists()
    done=set()
    start=time.monotonic()
    while True:
        finish=False
        with lock.open("rb")as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                finish=True
            except BlockingIOError:pass
            seen=[failed(line)for line in path.read_text().splitlines()]
            want={p for p in seen if p is not None and p not in done}
            if finish:
                want.update((p,k)for p in d.PANELS for k in range(slot,d.count(p),8)
                            if not (root/"raw60a"/f"{p}{k:03d}.json").exists())
        if want:
            def one(x):
                try:d.item(root,*x)
                except Exception as exc:
                    print("retry failed",x,type(exc).__name__,str(exc)[:100],flush=True)
            with ThreadPoolExecutor(2)as pool:list(pool.map(one,sorted(want)))
            done.update(want)
        if finish:
            for p in d.PANELS:
                for k in range(slot,d.count(p),8):d.item(root,p,k)
            break
        if time.monotonic()-start>20500:raise TimeoutError(slot)
        time.sleep(25.)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[3]),int(sys.argv[2]))
