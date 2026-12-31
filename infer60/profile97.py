"""Check clock and law recovery prior to committing the final reader."""
import sys,time,torch,numpy as np
from pathlib import Path
from . import double97 as w,state94 as s,paired90 as p,probe90 as read,opened80 as d
from .registry import table,save,ar
from .design80 import rms,ctr
from reach53.budget import configure

ROOT="profile97a"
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
    if device=="cuda":configure()
    else:torch.set_num_threads(2)
    out=[]
    for name,g,h,q,y in groups(home,i,device,total):
        path=root/f"{name}{g}.npz"
        f=path.with_suffix(".json")
        if not f.exists():
            zs=[]
            vs=[]
            for a,b in zip(h.split(batch),q.split(batch)):
                z,v=w.read(a,b,g,batch=batch)
                zs.append(z.cpu())
                vs.append(v.cpu())
                print("step",name,g,len(zs),len(a),round(time.time()-start,2),flush=True)
            z,v=torch.cat(zs),torch.cat(vs)
            pred,X=s.grade(z,v)
            assert pred.isfinite().all()and X.isfinite().all()
            sha=save(path,z=z.numpy(),v=v.numpy(),pred=pred.numpy(),diagnostics=X.numpy())
            ar.put(f,dict(name=name,gap=g,n=len(h),sha=sha,labels=s.NAMES))
        else:
            rec=ar.get(f)
            data=ar.load(path,rec['sha'])
            pred,X=torch.tensor(data["pred"]),torch.tensor(data["diagnostics"])
        y=ctr(y.cpu())
        ratio=d.ratios(pred,y,True)
        twin=name.endswith("_")
        hit=float((X[...,6]==32.).double().mean())if twin else ""
        default=float((X[...,16]==32.).double().mean())if twin else ""
        choose=float((X[...,29]==1).double().mean())
        for j,k in enumerate(s.NAMES):
            out.append(dict(name=name,gap=g,n=len(h),paired=int(twin),arm=k,error=ratio[j],
                         clock=hit,default=default,grid=choose,
                         error_proxy=float(X[...,4].mean()),confidence=float(X[...,14].mean())))
        print("checked",name,g,*[round(ratio[s.NAMES.index(k)],4) for k in
                ("Selected","ModelAverage","Movie144","Movie160","Movie176","Prior")],
              round(time.time()-start,2),flush=True)
    table(root/f"score{i}.csv",out)
    print("end",i,flush=True)


if __name__=="__main__":
    root,home,i,n,device,batch=sys.argv[1:]
    run(Path(home),Path(root),int(i),int(n),device,int(batch))
