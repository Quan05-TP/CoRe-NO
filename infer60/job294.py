"""H294. Measured mechanisms on reopened releases and new random solutions."""
import time,sys,numpy as np,torch
from pathlib import Path
from . import inverse294 as f,bases276 as dy,bases241 as hist,simulate246 as sim
from .registry import ar,table,save
from .report69 import archive
STAGE="mechanism294a"
K=(4,7)
REPEAT=72
BATCH=40
PANELS=("Rotor","Wake","Vortex1","Wind","Forced","Driven1","Vector","Front","Transport1","Mix","Two1","Riemann",
        "Vortex5","Driven5","Transport5","Two5")
INDEX={"Rotor":4,"Wind":5,"Vector":3,"Mix":1}
S=128


def file(root,k,b,i):return root/(k+"_"+str(b)+"_"+str(i)+".npz")


def dataset(home,name,i):
    if name in INDEX:
        # Each worker's seed generates one nonoverlapping block of synthetic records.
        j=INDEX[name]
        args,age=sim.sample(j,S//8,632920+7711*i)
        x=sim.evolve(args,j,6)
        h,q,y=sim.gather(x.float(),age)
        return h,q,y,age
    bank=dy if name in dy.PARTS else hist
    h,q=bank.get(home,name,14)
    return h[i::8],q[i::8],None,None


def fields(home,name,i):
    from . import score281 as a,score269 as b
    if name in INDEX:return dataset(home,name,i)[2:]
    y=a.observations(home,name,None)if name in dy.PARTS else b.truth(home,name)
    y=y[i::8]
    return y,torch.tensor([[13,14]],device=y.device).expand(len(y),-1)


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    print("begin",i,torch.cuda.get_device_name(0),flush=True)
    for b in K:
        for k in PANELS:
            path=file(root,k,b,i)
            tag=path.with_suffix(".json")
            if tag.exists():
                assert ar.stamp(path)==ar.get(tag)["sha"]
                continue
            h,q,_,_=dataset(home,k,i)
            n=len(h)
            h=h.repeat_interleave(2,0)
            q=q.flatten(0,1)
            torch.cuda.synchronize()
            t=time.perf_counter()
            a=[];z=[]
            for u,v in zip(h.split(BATCH),q.split(BATCH)):
                pred,meta=f.solve(u,v,b,REPEAT)
                a.append(pred)
                z.append(meta)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-t
            pred=torch.cat(a,0).reshape(n,2,len(f.LABELS),2,16)
            info=torch.cat(z,0).reshape(n,2,len(f.LABELS),-1)
            assert pred.isfinite().all() and info.shape[-1]==len(f.INFO)
            sha=save(path,pred=pred.cpu().numpy(),info=info.cpu().numpy())
            ar.put(tag,dict(panel=k,k=b,i=i,n=n,seconds=seconds,sha=sha))
            print("done",i,b,k,round(seconds,2),round(float(info[:,:,0,0].mean()),5),
                  round(float(info[:,:,0,16].mean()),4),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    rows=[]
    for b in K:
        for k in PANELS:
            for i in range(8):
                p=file(root,k,b,i)
                meta=ar.get(p.with_suffix(".json"))
                assert (meta["k"],meta["panel"],meta["i"],ar.stamp(p))==(b,k,i,meta["sha"])
                rows.append(meta)
    assert len({r["sha"]for r in rows})==len(rows)
    table(root/"timing.csv",rows)
    ar.put(root/"sealed.json",dict(tracks=f.LABELS,fields=f.INFO,iterations=4*REPEAT,
           base=hist.KEY,dy=dy.KEY,shards={file(root,r["panel"],r["k"],r["i"]).name:r["sha"]for r in rows}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["timing.csv","sealed.json"],"pack294_")


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    assert root==STAGE
    if i=="summary":seal(Path(root),Path(home))
    else:run(Path(root),Path(home),int(i))
