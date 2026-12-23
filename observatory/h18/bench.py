"""Training-only historical source subset for development on one device.

For each of the ten numerical panels, use RNG(18470234) to sample
24,576 unique indices in order from its own fitting partition. All local
validation examples come from the same fitting partitions (discarded
for formal model selection), or from historical development archives.
Do not use any future test example or H17 held outcome.
"""
from pathlib import Path
import numpy as np
import torch,sys,time,json
from . import scout,stock,losses,optim,alignment
from ..h17 import archive
from ..h15 import fit

def extract(source,name,root):
    p=source/"panels"/name
    meta=np.load(p/"meta.npy")
    eligible=np.flatnonzero(meta[:,16]>=3)
    sample=np.random.default_rng(18470234).choice(eligible,size=24576,replace=False)
    dest=root/"bench"/name
    dest.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(sample),4096):
        j=sample[i:i+4096]
        d={k:np.load(p/(k+".npy"),mmap_mode="r")[j]for k in stock.PLANS}
        d.update(id=j,y=meta[j,:16])
        if name in stock.prior.META:
            d["aux"]=np.load(p/"hidden.npy",mmap_mode="r")[j]
        np.savez_compressed(dest/(str(i)+".npz"),**d)

def pieces(root,name,src):
    if src in stock.PAIRED:
        p=root/("thickgen" if src=="chambers" else "devgen")/src
        paths=[p/f"s{i:02d}.{j:04d}.npz" for j in range(2)for i in range(4)]
    else:
        p=root/"bench"/src
        paths=[p/(str(i)+".npz")for i in range(0,24576,4096)]
    tags=[]
    for f in paths:
        with np.load(f)as d:
            dense=d["hidden"].reshape(len(d["y"]),500)if src in stock.PAIRED else (
                  d["aux"]if src in stock.META else None)
            if "id"in d:tags.extend(d["id"].tolist())
            if dense is not None:
                if not np.array_equal(dense.reshape(-1,5,10,10)[:,-1,3:7,3:7].reshape(-1,16),d["y"]):
                    raise ValueError(src)
            yield np.column_stack([d[name],d["y"]]+([dense]if dense is not None else []))
    if src not in stock.PAIRED and len(set(tags))!=24576:raise ValueError(src)

def data(root,name,device="cuda",mode="both"):
    out=dict(fit=[],dev=[],design=[],cal=[],aux={})
    for i,src in enumerate(stock.sources(mode)):
        chunks=list(pieces(root,name,src))
        q=torch.as_tensor(np.vstack(chunks),device=device)
        sizes=[len(q)-3*len(chunks[0])//2,len(chunks[0])//2,len(chunks[0])//2,len(chunks[0])//2]
        for key,t in zip(("fit","dev","design","cal"),q.split(sizes)):
            out[key].append((t[:,:75].contiguous(),t[:,75:91].contiguous()))
            if key=="fit"and src in stock.META:out["aux"][i]=t[:,91:].contiguous()
    return out


def dense(label):
    return label.startswith(("Opening.","Pencil.","Advance.","Path.","Flow.","Refract.",
                             "Adapted.","Direct.","Triad.","Relay.","Transfer.","Dual.","Rim."))

def train(d,name,arm,secs,seed,batch=360):
    fit.seedall(seed)
    torch.cuda.empty_cache()
    start=time.monotonic()
    label,_,method=arm.partition("+")
    m=scout.make(name,label,d).cuda()
    has=dense(label)
    if has:
        rows=losses.dense_rows(d,2)
        n=4*batch//12
        def objective(model,a,y):
            return losses.learn(model,a,y,n,n//2,method or "Consistency")
    elif hasattr(m,"objective"):
        rows=d["fit"]
        def objective(model,a,y):return model.objective(a,y)
    else:
        rows=d["fit"]
        objective=None
    rec,_,_=optim.train(m,rows,d["dev"],seed,arm,cap=secs,base=fit.elapsed(start),limit=130000,
                        batch=batch,formal=True,fixed_steps=512,anneal=True,warm_lr=.00135,
                        npaired=2,objective=objective)
    return m,rec

def run(root,old,secs,seeds,arms,plans=stock.PLANS):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in plans:
            d=data(root,name)
            dev=archive.load(old,name)
            for seed in seeds:
                for arm in arms:
                    m,rec=train(d,name,arm,secs,seed)
                    result={k:alignment.quality(m,*v)for k,v in dev.items()}
                    selected=min(rec["checks"],key=lambda row:row[2])
                    print(json.dumps(dict(plan=name,seed=seed,model=arm,
                        panels=result,dev=rec["dev"],chosen=rec["chosen"],steps=rec["steps"],
                        new=selected[3][-4:],cost=rec["funding"])),flush=True)
                    del m
            del d

if __name__=="__main__":
    if sys.argv[1]=="sample":
        for src in stock.prior.ALL:
            extract(Path(sys.argv[3 if src in stock.prior.META else 2]),src,Path(sys.argv[4]))
    else:
        run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),
            tuple(map(int,sys.argv[4].split(","))),sys.argv[5:])
