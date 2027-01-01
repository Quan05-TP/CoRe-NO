"""H322. Infer a solver-induced perturbation via independent per-case trials.

Dense eigencoordinates and sparse recurrence give independent predictions.
Each solution uses only the nominal type selected from recorded values.
Save candidate responses and residuals without opening public targets.
"""
from pathlib import Path
import numpy as np,sys,torch
from . import stencil321 as s
from .registry import ar,table,save
from .report69 import archive
t,b,p,e,a,g,D,r=s.t,s.b,s.p,s.e,s.a,s.g,s.D,s.r
STAGE="resolve322a"
JOBS=tuple((k,kd)for kd in ("cg","diag","bicg","fixed")for k in g.PANELS)
TOLS=(1.e-3,1.e-4,3.e-5,1.e-5,5.e-6,2.e-6,1.e-6,1.e-7)
FIXED=(7,8,9,10,11,12,13,14)


def regime(z,k,aux,h,c,info):
    # An explicit comparator with a decimal scale and law-dependent
    # substeps, motivated by prior exterior results. Only use these extra
    # fingerprints when close to a decimal scale and with repeated frames.
    rule=["step2","step5"]
    ix=torch.arange(len(c),device=c.device)
    law=info[:,9].long()
    out=aux[ix,law.new_tensor([4*p.RULES.index(key)+3 for key in rule])[law],0]
    rate=r.rounded(out[:,0])
    valid=((out[:,0]/rate-1.).abs()<.02)&(out[:,2]==0)&(out[:,4]>0)
    init=(h[:,:36]==h[:,36:72]).all(1)
    return law,rate,out[:,3],valid&init


@torch.no_grad()
def run(root,home,i):
    k,kind=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    v=a.m.tick()
    law,rate,edge,valid=regime(ref,k,aux,h,c,info)
    z=r.setup(home,k,kind)
    specs=FIXED if kind=="fixed"else TOLS
    shaped=[];rows=[]
    for level in (0,*specs):
        total=a.m.tick()
        cur=h.new_zeros((len(h),17,437))
        niter=h.new_zeros(len(h))
        keys=torch.stack([law.double(),rate],1)
        for key in keys[valid].unique(dim=0):
            sel=torch.where(valid&(keys==key).all(1))[0]
            kindlaw=int(key[0]);vel=float(key[1])
            rule="step5"if kindlaw else "step2"
            for j in sel.split(250):
                if level==0:
                    beta=c[j]@ref["coeff"].T+edge[j,None]*(c[j]@ref["edge"].T)
                    cur[j]=p.forward(ref,beta,kindlaw,rate[j],rate[j]*0.,rule,
                         torch.arange(2.,19.,device=c.device,dtype=D),slice(None))
                elif kind=="fixed":
                    cur[j],_=r.integrate(z,c[j],kindlaw,vel,"plain",level,edge[j])
                    niter[j]=level
                else:
                    cur[j],niter[j]=s.simulate(z,c[j],kindlaw,vel,kind,level,edge[j])
        if not level:base=cur
        # Nuisance model only. The summaries cover eligible cases. Missing
        # branches are marked by the validity flag for downstream fallback.
        diag,pr=r.estimate(k,z,cur,base,h,q,niter)
        assert cur.isfinite().all()and diag.isfinite().all()
        time=a.m.tick()-total
        arr=diag[valid].flatten(0,1).median(0).values.cpu().tolist()
        rows.append(dict(panel=k,kind=kind,setting=str(level),valid=int(valid.sum()),seconds=time,
                       iterations=float(niter.median()),**dict(zip(r.FIELDS,arr))))
        # Store perturbation relative to high-precision computation to
        # avoid subtracting two float32 snapshots in the next stage.
        shaped.append((cur-base).float())
        print(k,kind,level,round(arr[0],7),round(arr[6],7),round(time,2),flush=True)
    elapsed=a.m.tick()-v
    f=root/f"{i}.npz"
    sha=save(f,base=base.cpu().numpy(),defect=torch.stack(shaped[1:],1).cpu().numpy(),
            usable=valid.cpu().numpy(),law=law.cpu().numpy(),scale=rate.cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(domain=k,model=kind,rows=rows,seconds=elapsed,
             full=a.m.tick()-v,source=b.SOURCE,sha=sha,usable=int(valid.sum())))
    print("end",i,flush=True)


def seal(root,home):
    rows=[];files={};cost=[]
    for i,(k,kind)in enumerate(JOBS):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert meta["source"]==b.SOURCE and meta["sha"]==ar.stamp(f)
        rec=meta.pop("rows");cost.append(meta);rows+=rec
        files[str(i)]=meta["sha"]
        x=min(rec,key=lambda r:r["shape"])
        print(k,kind,meta["usable"],x["setting"],round(x["shape"],8),round(rec[0]["shape"],8),round(meta["seconds"],1))
    table(root/"times.csv",cost)
    table(root/"audit.csv",rows)
    ar.put(root/"sealed.json",dict(files=files,source=b.SOURCE,solvers=JOBS,cg=TOLS,fixed=FIXED))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["audit.csv","times.csv","sealed.json"],"pack322_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
