"""Second end-to-end reduction with a different ordering and contrast method."""
from pathlib import Path
import sys,time,numpy as np
from . import audit108 as a, reduce133 as r
from .registry import ar,table


def one(home,key,doc,row):
    group,tag,g,n,t,sha=row
    z=r.legacy.item(home/r.ROOT,tag,key)
    info,y,unused=r.legacy.verify(home,row)
    assert group=="public"and unused is None
    for name in r.GROUPS:
        names=np.array([w[name]for w in info["runs"]])
        np.testing.assert_array_equal(names[:,None]==names,z[name][:,None]==z[name])
    assert doc["readers"][533:]==list(r.lock.m.NAMES)
    part=dict(doc,readers=doc["readers"][:533])
    bound=dupe=0.
    visited=set()
    dest=a.measures(y[...,None,:]).sum(1)[...,0]
    limit=a.careful(dest,z["den"],dest[:,1:2])
    for j,k,x,d in a.readout(home,row,part):
        field=a.s.load(home,doc,row,"new",k,r.CLOCKS[j])["pred"]
        dupe=max(dupe,d)
        for start in range(0,n,8):
            cut=slice(start,start+8)
            err=a.measures(field[cut]-y[cut,:,None]).sum(1)
            base=a.measures(x[cut]-y[cut,:,None]).sum(1)
            full=np.concatenate((base,err),-1)
            bound=max(bound,a.careful(full,z["num"][cut,k,j],full[:,1:2]))
        visited.add((j,k))
    assert len(visited)==24
    return dict(panel=tag,gap=g,n=n,t=t,methods=617,replicates=24,answer=limit,
                tolerance_fraction=bound,max_repeated_relative=dupe,
                reduction=ar.stamp(home/r.ROOT/(tag+".npz")))


def run(root,home,key,i,count):
    doc=r.verified(home,key)
    start=time.time()
    for j,row in enumerate(sorted(r.lock.d.plans(home),key=lambda z:-z[3]*z[4])):
        if j%count!=i:continue
        item=one(home,key,doc,row)
        ar.put(root/(row[1]+".json"),dict(row=item,seal=key))
        print("confirmed",row[1],item["tolerance_fraction"],round(time.time()-start,2),flush=True)
    print("end",i,flush=True)


def collect(home,key):
    doc=r.verified(home,key)
    rows=[]
    for name in sorted(doc["records"]):
        log=ar.get(home/"audit133a"/(name+".json"))
        rec=log["row"]
        assert log["seal"]==key and rec["panel"]==name
        assert rec["reduction"]==ar.stamp(home/r.ROOT/(name+".npz"))
        rows.append(rec)
    assert len(rows)==10
    return rows


if __name__=="__main__":
    root,path,key,i,n=sys.argv[1:]
    run(Path(root),Path(path),key,int(i),int(n))
