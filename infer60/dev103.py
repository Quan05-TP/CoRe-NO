"""Check clock and law recovery prior to committing the final reader."""
import sys,time,torch,numpy as np
from pathlib import Path
from . import flex103 as w,reconcile98 as r,paired90 as p,probe90 as read,opened80 as d
from .registry import table,save,ar
from .design80 import rms,ctr
from reach53.budget import configure

ROOT="scaled103a"
SAMPLE=24
PANEL=None


def groups(home,i,device,n=24):
    for offset,(g,m)in enumerate((g,m) for g in p.GAPS for m in p.MODES):
        for j,test in enumerate(p.FAMILIES):
            if (offset*3+j)%n!=i:continue
            h,q,y=read.read(home/"verify90a",m,g,test,device,"verify")
            yield f"{m}_{test}_",g,h[:SAMPLE*2],q[:SAMPLE*2],y[:SAMPLE].flatten(0,1)[:,None]
    for j,(m,_,g,h,q,y)in enumerate(d.studies(home,(14,4),device,limit=PANEL)):
        if j%n==i:yield m,g,h,q,y


@torch.no_grad()
def run(home,root,i,total,device,batch):
    start=time.time()
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    out=[]
    for name,g,h,q,y in groups(home,i,device,total):
        path=root/f"{name}{g}.npz"
        f=path.with_suffix(".json")
        if not f.exists():
            views=[]
            for a,b in zip(h.split(batch),q.split(batch)):
                views.append(tuple(x.cpu()for x in w.read(a,b,g,batch=batch)))
                if len(views)%4==0:
                    print("step",name,g,len(views),len(h),round(time.time()-start,2),flush=True)
            z,v,L=map(torch.cat,zip(*views))
            sha=save(path,z=z.numpy(),v=v.numpy(),length=L.numpy())
            ar.put(f,dict(name=name,gap=g,n=len(h),sha=sha,labels=r.ROLES))
        else:
            rec=ar.get(f)
            data=ar.load(path,rec['sha'])
            z,v,L=[torch.tensor(data[k])for k in ("z","v","length")]
        pred,mix,diag,length=w.profile(z,v,L,q.cpu(),g)
        y=ctr(y.cpu())
        ratio=d.ratios(pred*mix[...,None],y,True)
        for j,k in enumerate(r.ROLES):
            out.append(dict(name=name,gap=g,n=len(h),paired=int(name.endswith("_")),arm=k,
                 error=ratio[j],weight=float(mix[...,j].mean()),period=float(length.mean()),
                 mad=float((length-160.).abs().median()),peak=float(diag[...,3].mean())))
        print("checked",name,g,*[round(ratio[r.ROLES.index(k)],4) for k in
                ("Active","Stable","Coherent","Full","NoState")],round(float(length.median()),3),
              round(time.time()-start,2),flush=True)
    table(root/f"score{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    root,i,home=sys.argv[1:]
    run(Path(home),Path(root),int(i),8,"cuda",2)
