"""Repeatability experiment on held Fourier groups, separate from spatial scores.

Exact equality is imposed only on the first observation after quantization.
All further acquisitions use a common bank of times and physical channels.
Data storage and fitting never use the secondary velocity proxy.
"""
from pathlib import Path
import sys,json
import numpy as np
from . import ensembles as E
from ..h15.ranges import read,write,npfile,sha

MEASURE=tuple(range(1,9))
FUTURE=(10,16,24,40)
UNITS=1_000_000
N=E.CUT
SAMPLES=75

def rounded(x):
    q=np.rint(x.astype("f8")*UNITS).astype(np.int64)
    if np.any(q!=q[:1]):raise ValueError("initial alias")
    return q[0]

def gather(folder):
    ranges=json.loads((folder/"ranges.json").read_bytes())
    group={}
    seen=set()
    if len(ranges)!=(10 if folder.name=="test"else 80):raise ValueError("group count")
    for r in ranges:
        gid=r["gid"]
        f=folder/f"{gid:04d}.npz"
        if sha(f.read_bytes())!=r["export"]:raise ValueError("export changed")
        a=read(f)
        v=a["v"]
        if str(a["key"])!=r["chunk"]or int(a["gid"])!=gid:raise ValueError("group")
        if v.shape!=(E.B if folder.name=="test"else E.A,len(E.FRAMES),N):raise ValueError("shape")
        start=rounded(v[:,0])
        tag=sha(start.tobytes())
        if tag in seen:raise ValueError("reused initial")
        seen.add(tag)
        if (gid in E.PINS[folder.parent.name][1])!=(folder.name=="test"):raise ValueError(gid)
        obs=v[:,[E.FRAMES.index(t)for t in MEASURE]].copy()
        ans=v[:,[E.FRAMES.index(t)for t in FUTURE]].copy()
        group[gid]=(start,obs,ans)
    return group,seen


def prepare(root,source_only=False):
    book={}
    for k in E.PINS:
        d=root/k
        train,old=gather(d/"source")
        if source_only:parts=[("fit",train)]
        else:
            test,novel=gather(d/"test")
            if old&novel or set(train)&set(test):raise ValueError("held overlap")
            parts=[("fit",train),("blind",test)]
        record={}
        for split,data in parts:
            rows=[]
            for gid,(start,x,y)in data.items():
                dest="fit" if split=="fit"else "queries"
                f=root/"repeated"/dest/k/f"{gid:04d}.npz"
                if split=="fit":
                    npfile(f,initial=start,x=x,y=y)
                    item=dict(gid=gid,input=sha(f.read_bytes()))
                else:
                    g=root/"targets"/k/f"{gid:04d}.npz"
                    npfile(f,initial=start,x=x)
                    npfile(g,y=y)
                    item=dict(gid=gid,input=sha(f.read_bytes()),target=sha(g.read_bytes()))
                rows.append(item)
            record[split]=rows
        print(k,len(train),len(parts[-1][1])if len(parts)>1 else 0,flush=True)
        book[k]=record
    f=root/"repeated"/("fit.json"if source_only else "manifest.json")
    write(f,dict(precision=UNITS,observations=MEASURE,future=FUTURE,n=N,records=book))
    print(sha(f.read_bytes()))

if __name__=="__main__":prepare(Path(sys.argv[1]),"source"in sys.argv[2:])
