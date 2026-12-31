"""Cache only development cases for conditional transfer analysis."""
from pathlib import Path
import torch,time,sys
from . import transit84 as tr,opened80 as dev
from .registry import table,save,ar

FIELDS=("est","scale","context","meta","proxy","raw")


def path(root,p,g):
    return root/(p+str(g)+".npz")


def read(root,p,g,device):
    f=path(root,p,g)
    z=ar.load(f,ar.get(f.with_suffix(".json"))["sha"])
    return tuple(torch.as_tensor(z[k],device=device).double()for k in (*FIELDS,"y"))


@torch.no_grad()
def run(dest,home,slot,total,device,limit=0):
    start=time.time()
    torch.set_num_threads(3 if device=="cpu"else 1)
    for i,(p,d,g,h,q,y)in enumerate(dev.studies(home,(14,4),device,limit=limit or None)):
        if i%total!=slot:continue
        f=path(dest,p,g)
        if f.with_suffix(".json").exists():
            assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
            continue
        step=2 if device=="cpu"else 8
        res=[]
        for j,(a,b)in enumerate(zip(h.split(step),q.split(step))):
            row=tr.packet(a,b,g)
            res.append(row)
            if j%20==0:print("block",p,g,j,len(h),round(time.time()-start,2),flush=True)
        tensors={k:torch.cat(v).cpu().numpy()for k,v in zip(FIELDS,zip(*res))}
        sha=save(f,y=y.cpu().numpy(),**tensors)
        ar.put(f.with_suffix(".json"),dict(sha=sha,panel=p,gap=g,count=len(h)))
        print("finished",p,g,len(h),round(time.time()-start,2),flush=True)
        if limit:break
    print("end",slot,flush=True)


if __name__=="__main__":
    name,home,slot,total,device,*args=sys.argv[1:]
    run(Path(name),Path(home),int(slot),int(total),device,*map(int,args))
