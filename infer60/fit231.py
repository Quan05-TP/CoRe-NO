"""H231. Fixed two-clock training of eight replicas. Open development only."""
import torch,sys,numpy as np
from pathlib import Path
from . import bank228 as b,stack218 as n,report150 as report
from .registry import ar,table,save
from .report69 import archive
STAGE="fit231a"
MODES=n.MODES
TRACKS=("fixed","time")
UPDATES=4096
BUDGET=30.
SEED=2318879
SOLVER="6da779098ae7db867470aa0884925e0be8f0e20d758fedd5e8118cedc8daf8dd"


def path(root,i,clock,method):return root/f"fit_{i}_{clock}_{method}.npz"


def restore(root,i,clock,doc):
    ans=[]
    for key in MODES:
        f=path(root,i,clock,key)
        data=ar.load(f,doc["checkpoints"][f.name])
        model=n.Net()
        assert set(model.state_dict())==set(data)
        model.load_state_dict({k:torch.as_tensor(v)for k,v in data.items()},strict=True)
        ans.append(model.cuda().eval())
    return ans


def run(root,home,i):
    torch.backends.cuda.matmul.allow_tf32=False
    b.sol.p.b.timecheck()
    assert ar.stamp(home/b.sol.ROOT/"sealed.json")==SOLVER
    dat,y,l,_=b.dataset(home,True)
    src=n.getinputs(dat,y)
    all0=l!=7
    assert all0.all()
    rows=[]
    seed=SEED+991*i
    # Identical warm-up to compile every objective before setting a time cap.
    for mode in MODES:n.train(mode,src,all0,928,48)
    for clk in TRACKS:
        a=i%len(MODES)
        for mode in MODES[a:]+MODES[:a]:
            f=path(root,i,clk,mode)
            if f.with_suffix(".json").exists():
                item=ar.get(f.with_suffix(".json"))
                assert item["sha"]==ar.stamp(f)
                rows.append(item)
                continue
            end=UPDATES if clk=="fixed"else 32768
            fit,entry=n.train(mode,src,all0,seed,end,limit=None if clk=="fixed"else BUDGET)
            sha=save(f,**{k:t.cpu().numpy()for k,t in fit.state_dict().items()})
            item=dict(slot=i,mode=mode,clock=clk,seed=seed,sha=sha,**entry)
            ar.put(f.with_suffix(".json"),item)
            rows.append(item)
            print(mode,clk,entry,flush=True)
    table(root/f"cost{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[r for i in range(8)for r in report.read(root/f"cost{i}.csv")]
    assert len(rows)==48
    parts={}
    for r in rows:
        f=path(root,int(r["slot"]),r["clock"],r["mode"])
        assert int(r["parameters"])==46802 and int(r["seed"])==SEED+991*int(r["slot"])
        assert np.isfinite(float(r["loss"]))
        assert ar.stamp(f)==r["sha"] and f.name not in parts
        if r["clock"]=="fixed":assert int(r["steps"])==UPDATES
        else:assert float(r["seconds"])>=BUDGET and int(r["steps"])%8==0
        parts[f.name]=r["sha"]
    table(root/"cost.csv",rows)
    ar.put(root/"sealed.json",dict(checkpoints=parts,cost=ar.stamp(root/"cost.csv"),
                modes=MODES,updates=UPDATES,seconds=BUDGET,solver=SOLVER,seed=SEED))
    print("locked",ar.stamp(root/"sealed.json"),flush=True)
    for key in MODES:
        z=[r for r in rows if r["mode"]==key and r["clock"]=="time"]
        print(key,np.mean([float(v["steps"])for v in z]),max(float(v["seconds"])for v in z))
    archive(home,root,["cost.csv","sealed.json"],"pack231_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
