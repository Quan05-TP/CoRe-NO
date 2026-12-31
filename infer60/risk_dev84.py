"""RMS transfer risk compared with held-out outcomes. No new public runs."""
from pathlib import Path
import torch,sys,time
from . import rule84 as r,proxy84 as p
from .registry import table,save,ar
from .design80 import ctr,rms


def score(dest,home,root):
    torch.set_num_threads(3)
    records=[]
    diag=[]
    for f in sorted((home/root).glob("*.json")):
        v=ar.get(f)
        name,g=v["panel"],v["gap"]
        *args,y=p.read(home/root,name,g,"cpu")
        pred,meta=r.solve(*args)
        assert pred.isfinite().all() and meta.isfinite().all()
        t=ctr(y)
        amp=rms(t)
        err=rms(pred-t[:,:,None])
        risk=err.sum((0,1))/amp.sum()
        print(name,g,len(t),*(round(float(risk[k]),5)for k in (0,1,2,3,4,5,6,13,17,23)),
              r.ARM[int(risk.argmin())],round(float(risk.min()),5),flush=True)
        for k,a in enumerate(r.ARM):
            records.append(dict(panel=name,gap=g,arm=a,count=len(t),error=float(risk[k])))
        base=err[:,:,3]
        gain=base-err[:,:,0]
        magnitude=rms(pred[:,:,0]-pred[:,:,3])
        promised=meta[:,:,5]*args[1][:,20:]
        active=meta[:,:,3]>0
        hit=gain>=promised-1.e-12*amp
        assert (promised[~active]==0).all()and (promised>=0).all()
        bound=promised-magnitude-1.e-11*(amp+args[1][:,20:])-1.e-28
        assert bound.max()<=0,(name,g,float(bound.max()),torch.nonzero(bound>0)[:5])
        for j in range(len(t)):
            diag.append(dict(panel=name,gap=g,record=j,total=amp[j].sum().item(),ticks=t.size(1),
                   spatial=base[j].sum().item(),gain=gain[j].sum().item(),offered=promised[j].sum().item(),
                   effect=magnitude[j].sum().item(),active=int(active[j].sum()),hit=int((active[j]&hit[j]).sum()),
                   signed=float(meta[j,:,10].mean()),power=float(meta[j,:,20].mean()),
                   threshold=float(meta[j,:,13].mean()),trust=float(meta[j,:,9].mean())))
        z=dest/(name+str(g)+".npz")
        stamp=save(z,pred=pred.numpy(),meta=meta.numpy())
        ar.put(z.with_suffix(".json"),dict(sha=stamp,labels=r.ARM,columns=r.REPORT))
    if root=="proxy84a"and dest.name.startswith("early"):
        print("partial",len(records)//len(r.ARM))
        return
    assert len(records)==24*len(r.ARM)
    table(dest/"summary.csv",records)
    table(dest/"decision.csv",diag)
    print("end",flush=True)


if __name__=="__main__":
    name,home,stage=sys.argv[1:]
    score(Path(name),Path(home),stage)
