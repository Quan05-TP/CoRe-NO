"""Hash-only duplicate audit. No estimator, weights or new response access."""
from pathlib import Path
import sys,h5py,numpy as np
from collections import defaultdict
from . import opened80 as dev,packet96 as old,prepare80 as core,prepare110 as fresh
from .apply110 import INV
from .registry import ar,table


def run(home,root):
    reserves=home/"release110a"
    f=reserves/"inventory.json"
    assert ar.stamp(f)==INV
    inventory=ar.get(f)
    result=[]
    for g in (14,4):
        seen=defaultdict(list)
        def add(label,h,q):
            assert h.shape==(4060,)and q.shape[1:]==(75,)
            seen[label].append(fresh.stamp(np.r_[h,q.ravel()]))
        for n,_,_,h,q,_ in dev.studies(home,device="cpu",gaps=(g,)):
            for x,y in zip(h.numpy(),q.numpy()):add("opened_"+n,x,y)
        for tag,gg,n,t,key in old.studies(home,"public"):
            if g!=gg:continue
            x=ar.load(home/"release80a"/"instrument"/(tag+".npz"),key)
            for h,q in zip(x["h"],x["q"]):add("H106_"+tag,h,q)
        file=home/"field66a/source/test.h5"
        assert file.is_file()
        if file.is_file():
            assert ar.stamp(file)=="a886f2fecf9e55c58a9b21cbaa5ce30ed0c4921a5e1b363c97f71e6895f3287a"
            with h5py.File(file,"r")as source:
                for name in sorted(source):
                    u=source[name]["Pressure"][:,0]
                    for a,b in core.centers(*u.shape[-2:]):
                        h,q=core.extract(u,g,a,b)[:2]
                        add("H66_SIDA",h,q)
        for p in fresh.LABELS:
            file=reserves/"metadata"/(p+".json")
            assert ar.stamp(file)==inventory[p]["record"]
            keys=[r["signature"+str(g)]for r in ar.get(file)["runs"]]
            assert len(keys)==inventory[p]["n"]
            for label,values in seen.items():
                common=set(keys).intersection(values)
                result.append(dict(panel=p,gap=g,views=len(keys),distinct=len(set(keys)),
                                   source=label,other=len(values),matches=len(common)))
            seen["new_"+p]=keys
        print("audited",g,len(seen),len(seen.get("H66_SIDA",[])),flush=True)
    table(root/"overlap.csv",result)
    print("pairs",len(result),"matched",sum(v["matches"]for v in result),flush=True)


if __name__=="__main__":
    job,path=sys.argv[1:]
    run(Path(path),Path(job))
