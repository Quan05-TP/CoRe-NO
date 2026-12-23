"""Cache all 64 possible acquisitions on disjoint development splits only."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from . import packets as P,fit,dev,stream as S

def arrays(out,which):
    if which=="historical":
        with np.load(out/"historical.npz")as data:
            a=[data[k]for k in dev.R]
        return np.vstack(a),np.array(list(map(len,a)))
    if which not in ("design","dev","cal"):raise ValueError(which)
    with np.load(out/(which+".npz"))as d:
        return d["rows"],d["sizes"]

def rms(x):return np.sqrt(np.mean(np.square(x),axis=-1))

@torch.no_grad()
def candidates(m,x,device="cuda"):
    z=torch.as_tensor(x,dtype=torch.float32,device=device)
    pm=torch.as_tensor(P.masks(),device=device)
    def block(u):
        q=pm[None].expand(len(u),-1,-1).reshape(-1,S.N)
        w=u[:,None].expand(-1,len(pm),-1).reshape(-1,S.N)
        available=torch.where(q,w,torch.nan)
        return m(available,q).view(len(u),len(pm),S.Y)
    return torch.cat([block(u)for u in z.split(8)]).cpu().numpy()

def pilot(out,folder,label,steps,seed):
    start=time.monotonic()
    kind,g=label.split(".")
    torch.cuda.empty_cache()
    dest=folder/(label+"."+str(steps)+"."+str(seed))
    if dest.with_suffix(dest.suffix+".json").exists():raise FileExistsError(dest)
    m,r=fit.fit(out,seed,kind,int(g),"catalog",steps,patterns=P.masks())
    result={}
    for split in ("historical","design","cal"):
        v,n=arrays(out,split)
        a=candidates(m,v[:,:S.N])
        result[split]=a
        if not np.isfinite(a).all():raise ValueError("nonfinite")
    r["total"]=time.monotonic()-start
    print(label,steps,seed,r["selected"],round(r["val"],6),round(r["total"],2),flush=True)
    np.savez(str(dest)+".npz",**result)
    torch.save(m.state_dict(),str(dest)+".pt")
    Path(str(dest)+".json").write_text(json.dumps(r)+"\n")

if __name__=="__main__":
    out=Path(sys.argv[1])
    folder=out/"menu"
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in map(int,sys.argv[3].split(",")):
            for name in sys.argv[4:]:pilot(out,folder,name,int(sys.argv[2]),seed)
