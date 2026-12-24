"""Second shared grid operation, run only from sealed exterior packets."""
from pathlib import Path
import json,sys,time
import numpy as np
from . import refit as J, front as F


def partition(record):
    i = np.flatnonzero(record["branch"]==0)
    r = {k[4:]:a for k,a in record.items()if k.startswith("var_")}
    if any(len(a)!=len(i)for a in r.values())or (len(i)>0 and "fit"not in r):
        raise ValueError("index mismatch")
    return i,r


def jobs(root,mode,pin):
    base = root/"physics"/mode
    out = root/"finer"/mode
    if F.sha(base/"manifest.json")!=pin:
        raise ValueError("physics manifest")
    ledger = json.loads((base/"manifest.json").read_bytes())
    count = 0
    for j,(s,q,r,cost,f)in enumerate(F.batches(root,mode,ledger["input"])):
        if ledger["ledger"][j]!=[f.name,F.sha(f),cost]:
            raise ValueError("physics mismatch")
        idx,o = partition(r)
        target = out/f.name
        yield q[idx],o,target,f
        count += 1
    if count!=len(ledger["ledger"]):
        raise ValueError("coverage")


def precompute(root,mode,pin):
    out = root/"finer"/mode
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    start = time.perf_counter()
    for j,(x,o,target,f)in enumerate(jobs(root,mode,pin)):
        if len(x):
            if not target.is_file():
                J.save(target,x,o,mode)
            _,bill = J.load(target,x,o,mode,False)
            rows.append([target.name,F.sha(target),bill])
        else:
            bill = 0.
            rows.append([target.name,None,bill])
        print("finer",mode,j+1,round(bill,2),round(time.perf_counter()-start,1),flush=True)
    g = out/"manifest.json"
    doc = dict(source=pin,ledger=rows)
    if g.is_file() and json.loads(g.read_bytes())!=doc:
        raise ValueError("receipt")
    g.write_bytes((json.dumps(doc,sort_keys=True,indent=2)+"\n").encode())
    print("manifest",mode,F.sha(g),round(sum(v[2]for v in rows),2),flush=True)


if __name__=="__main__":
    precompute(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
