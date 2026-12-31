"""Compute held-out-system feature blocks with no access to reserved data."""
from pathlib import Path
import time,sys,torch
from . import design80 as d,opened80 as dev
from .registry import ar,save

LABELS=("out","scale","context","errors","gram","offset","signal","variance")


@torch.no_grad()
def run(root,home,node,device,parts=2):
    torch.set_num_threads(4 if device=="cpu"else 1)
    start=time.time()
    rows=[]
    for k,(p,stride,g,h,q,y)in enumerate(dev.studies(home,(14,4),device)):
        if k%parts!=node:continue
        tag=f"{p}_{stride}_{g}"
        dest=root/(tag+".npz")
        if not dest.exists():
            batches=[d.pack(a,b,g)for a,b in zip(h.split(12),q.split(12))]
            z={key:torch.cat(t).cpu().numpy() for key,t in zip(LABELS,zip(*batches))}
            sha=save(dest,**z,y=y.cpu().numpy())
        else:sha=ar.stamp(dest)
        rows.append(dict(name=tag,study=p,count=len(h),steps=y.shape[1],gap=g,sha=sha))
        print("checked",p,g,len(h),round(time.time()-start,2),flush=True)
    ar.put(root/f"proof{node}.json",rows)
    print("end",node,flush=True)


if __name__=="__main__":
    job,num,path,device,*args=sys.argv[1:]
    run(Path(job),Path(path),int(num),device,*map(int,args))
