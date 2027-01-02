"""Inspect and mirror only complete inputs on each assigned training node."""
import shutil,sys,json
from pathlib import Path
from local517 import location,transfer
from profiles512 import REGIMES
from challenge527 import CONDITIONS
from concurrent.futures import ThreadPoolExecutor

BANKS=('candidate521','responses551','pooled553','blind527','withheld551','withheld553')
GiB=2**30
def required(bank):
    assert bank in BANKS
    return ('expanded',*REGIMES)if bank in BANKS[:3]else CONDITIONS

def source(home,task,bank):
    assert task in ('sv','sm')
    for kind in required(bank):
        for j in range(4):
            yield home/bank/task/kind/str(j)

def occupied(p):
    return sum(f.stat().st_size for f in p.glob('*')if f.is_file())

def stats(home):
    top=location(home)
    print('node remaining GiB',round(shutil.disk_usage(top).free/GiB,1),flush=True)
    for task in ('sv','sm'):
        for bank in BANKS:
            pairs=[(p,top/p.relative_to(home)) for p in source(home,task,bank)]
            ready=[p for p,q in pairs if (p/'done.json').is_file()]
            onnode=[q for p,q in pairs if (q/'done.json').is_file()]
            print(task,bank,'shared/node',len(ready),len(onnode),'GiB',
                  *[round(sum(map(occupied,s))/GiB,2)for s in (ready,onnode)],flush=True)

def mirror(home,task,bank):
    top=location(home)
    jobs=[]
    for p in source(home,task,bank):
        q=top/p.relative_to(home)
        metadata=(p/'done.json').read_bytes()
        m=json.loads(metadata)
        assert m['kind']==p.parent.name and str(m['shard'])==p.name
        if (q/'done.json').is_file():
            assert (q/'done.json').read_bytes()==metadata
        else:jobs.append((p,q))
    needed=sum(occupied(p) for p,q in jobs)
    assert shutil.disk_usage(top).free>needed+100*GiB,(needed,shutil.disk_usage(top))
    with ThreadPoolExecutor(max_workers=2)as pool:
        assert all(pool.map(transfer,jobs))
    print('mirrored',task,bank,len(jobs),round(needed/GiB,2),flush=True)

if __name__=='__main__':
    home=Path(sys.argv[1])
    if len(sys.argv)==2:stats(home)
    for arg in sys.argv[2:]:
        t,b=arg.split('/')
        mirror(home,t,b)
