"""Independent CPU verification by Helmert contrasts and layout indicators."""
import sys
from pathlib import Path
import numpy as np
from . import book70 as b, audit69 as prior
from .audit69 import TOL,direct,compare
from .book70 import ar,READERS,ACTIONS,table


def run(home,dest,slot,key):
    proof=b.registered(home,key,b.FORECAST)
    order=b.registered(home,proof["parent"],b.PURCHASE)
    previous,doc,receipt,old=b.past.sealed(home,b.OLD)
    inv=b.identities(home)
    r=home/b.RED/str(slot)
    check=ar.get(r/"proof.json")
    assert check["seal"]==key and check["slot"]==slot
    rows=[]
    for p,g in b.PLANS:
        y=b.arrays(home,inv,p,g,"answer").reshape(-1,16)
        code=b.name(p,g)
        m=b.STEPS[p]
        starts=np.arange(0,len(y),b.HOLES[p]*m)
        assert len(starts)==b.RUNS[p]
        for t in b.TICKS:
            name=t+code
            current=b.load(home,proof,slot,t,p,g)["field"]
            picks=b.load(home,order,slot,t,p,g)["choice"]
            assert (picks[:,b.FIXED]==np.arange(6)).all()
            if p in b.FRESH:
                def predict(a):return current[:,a]
            else:
                linear,s=prior.inputs(home,inv["prior"],doc,code)
                fields=dict(linear)
                for k in prior.TRAINED:
                    sha=doc["entries"][f"{slot}/{t}/{k}/{code}"]
                    z=ar.load(home/prior.FORE/t/str(slot)/k/(code+".npz"),sha)
                    fields[k]=z.pop("pred")
                    if k==prior.PRIMARY:z.pop("audit")
                    fields.update(z)
                assert set(fields)==set(prior.MODEL)
                prev=ar.load(home/b.past.FORECAST/str(slot)/(name+".npz"),
                     previous["fields"][f"{slot}/{t}/{code}"])["field"]
                aux=ar.load(home/prior.FORE/"historical"/t/str(slot)/(code+".npz"),
                            doc["history"][f"{slot}/{t}/{code}"])["raw"]
                def predict(a):
                    v=np.stack([fields[k][:,a]for k in prior.MODEL],axis=1)*s[:,a,None,None]
                    return np.concatenate((current[:,a],prev[:,a],aux[:,a],v),1)
            ref=direct(predict,y,picks,starts,m,READERS,ACTIONS)
            test=ar.load(r/(name+".npz"),check["files"][name])
            q=compare(ref,test)
            rows.append(dict(slot=slot,clock=t,panel=p,gap=g,units=len(starts),**q))
            print("complete",slot,name,q["max_score"],flush=True)
            del ref,test,predict,current
            if p not in b.FRESH:del prev,aux,fields
    assert len(rows)==32
    f=dest/(str(slot)+".csv")
    table(f,rows)
    ar.put(f.with_suffix(".json"),dict(slot=slot,seal=key,sha=ar.stamp(f),
          proof=ar.stamp(r/"proof.json"),points=sum(q["points"]for q in rows),
          maximum=max(max(q["max_unit"],q["max_score"])for q in rows)))
    print("end",slot,flush=True)


if __name__=="__main__":
    task,i,root,key=sys.argv[1:]
    assert task==b.AUDIT
    run(Path(root),Path(root)/task,int(i),key)
