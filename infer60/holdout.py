"""Isolated input steward for the registered propagation companion records."""
import sys, time, io, h5py
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from . import data
from .data import ar
from .finish_data import Continued

SPECS={
    "diff":(4719844432,600,1),
    "burgers":(9437411800,600,2),
    "gs_alpha":(1573084240,100,2),
    "decay_turb":(4719844432,600,1),
}
EQUATIONS=tuple(SPECS)
N=96
GAP=14
ROWS=54*N
SPLIT="split61a"
ADDRESS="raw61a"


class Stream(Continued):
    def __init__(self,home,name,i):
        self.prefix=home/"range61a"/f"{name}_{i:02d}"
        self.url=data.PDE+name+".hdf5"
        self.size=SPECS[name][0]
        self.pos=0
        self.chunks={}
        self.memo={}
        self.head=self.part(0,65536)


def download(home,s,i):
    total,n,channels=SPECS[s]
    row=n-N+i
    path=home/ADDRESS/f"{s}_{i:02d}.npz"
    rec=path.with_suffix(".json")
    if not rec.exists():
        r=Stream(home,s,i)
        with h5py.File(r,"r")as h:
            g=h["sims"]
            assert len(g)==n
            d=g[f"sim{row}"]
            assert d.shape==(30,channels,256,256) and d.chunks is None and d.dtype.str=="<f4"
            off=d.id.get_offset()
            initial=r.read_frames(d,None,0,1)
            fields=[r.read_frames(d,None,t,7)for t in (5,19)]
        a=data.merge([data.windows(s,b[:,0],t)for t,b in enumerate(fields)])
        assert a["x"].shape==(54,3,6,75)
        a["x"]=a["x"][:,data.GAPS.index(GAP)]
        a["row"]=np.full(54,i,"i2")
        key=ar.pack(path,**a)
        ar.put(rec,dict(sha=key,row=row,i=i,url=r.url,offset=off,total=total,ranges=r.chunks,
            initial=ar.sha(initial.tobytes()),block=ar.sha(np.stack(fields).tobytes())))
    obj=ar.get(rec)
    assert obj["sha"]==ar.stamp(path)
    assert (obj["row"],obj["i"],obj["url"],obj["total"])==(row,i,data.PDE+s+".hdf5",total)
    return obj


def collect(home,dest,slot):
    def work(s,i):
        for j in range(4):
            try:
                download(home,s,i)
                print("complete",slot,s,i,flush=True)
                return
            except (OSError,RuntimeError) as err:
                print("retry",slot,s,i,j,str(err)[:150],flush=True)
                if j==3:raise
                time.sleep(5*(j+1))
    jobs=[(s,i)for i in range(slot,N,8)for s in EQUATIONS]
    with ThreadPoolExecutor(max_workers=3)as pool:
        futures={pool.submit(work,*x):x for x in jobs}
        failed=[]
        for job in as_completed(futures):
            try:job.result()
            except Exception as ex:
                print("failed",futures[job],str(ex)[:140],flush=True)
                failed.append(futures[job])
        if failed:raise RuntimeError(failed)
    ar.put(dest/f"done{slot}.json",dict(slot=slot,jobs=jobs))
    if slot==0:
        for _ in range(4500):
            if all((dest/f"done{j}.json").is_file()for j in range(8)):break
            time.sleep(5)
        else:raise TimeoutError("other downloads")
        seal(home)
    print("end",slot,flush=True)


def seal(home):
    # No answer or extra read from any prior archive. Compare content hashes.
    prior=home/"split60a"
    pkey=ar.stamp(prior/"manifest.json")
    assert pkey=="666778ee10ce09de978388db37dcedb202f0c6a284ae8c175e55afc18ba9ed38"
    doc=ar.get(prior/"manifest.json")
    known={k:set()for k in ("initial","block")}
    for s,meta in doc["panels"].items():
        source=prior/(s+".json")
        assert ar.stamp(source)==meta["source"]
        for item in ar.get(source):
            for k in known:known[k].update(item["proof"][k])
    records={}
    collisions=[]
    for s in EQUATIONS:
        entries=[]
        buf=[]
        for i in range(N):
            rec=download(home,s,i)
            for k in known:
                if rec[k] in known[k]:collisions.append((s,i,k,rec[k]))
                known[k].add(rec[k])
            entries.append(rec)
            buf.append(ar.load(home/ADDRESS/f"{s}_{i:02d}.npz",rec["sha"]))
        z=data.merge(buf)
        x=z.pop("x")
        assert x.shape==(ROWS,6,75) and (x[:,:,:27]==x[:,:1,:27]).all()
        assert np.array_equal(z["row"],np.arange(N).repeat(54))
        pilot=ar.pack(home/"pilot61a"/(s+".npz"),v=x[:,0,:27])
        extra=ar.pack(home/"extra61a"/(s+".npz"),v=x[:,:,27:])
        answer=ar.pack(home/"answer61a"/(s+".npz"),**z)
        origin=home/SPLIT/(s+".json")
        ar.put(origin,entries)
        records[s]=dict(origin=ar.stamp(origin),pilot=pilot,extra=extra,answer=answer,
                        rows=[(r["row"],r["initial"],r["block"])for r in entries])
    file=home/SPLIT/"manifest.json"
    ar.put(file,dict(panels=records,prior=pkey,collisions=collisions,gap=GAP))
    print("seal",ar.stamp(file),"records",N*len(records),"collisions",len(collisions),flush=True)


if __name__=="__main__":
    job,slot,home=sys.argv[1:]
    if job=="seal":seal(Path(home))
    else:collect(Path(home),Path(job),int(slot))
