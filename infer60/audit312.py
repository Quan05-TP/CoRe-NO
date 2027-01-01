"""H312. Test whether numerical assembly variants explain measured errors.

Every probe uses only raw exterior inputs. Include controls that use
physical constants from the source paper. Keep them out of the fit.
"""
from pathlib import Path
import numpy as np,sys,torch
from . import probe308 as b,precision311 as f
from .registry import ar,table,save
from .report69 import archive
p=b.p
e=p.e
a=e.a
D=p.D
STAGE="audit312a"
ROOT="571e68f16fa61fc28363cf96bd298ccc99d3e9c2a9f90e59b6b59a05df778355"
SPEC=("step2","step4","step5","step6","mid5","exact")


def read(home,i):
    root=home/f.ROOT
    k,m=f.JOBS[i]
    assert ar.stamp(root/"sealed.json")==ROOT
    path=f.name(root,k,m)
    state=ar.load(path,ar.get(root/"sealed.json")["files"][path.name])
    return {k:torch.as_tensor(v,device="cuda")for k,v in state.items()}


def simulated(z,c,ix,law,rule,rate,off,edge):
    tt=torch.arange(2.,19.,device=c.device,dtype=D)
    coeff=c[ix]@z["coeff"].T+edge[ix,None]*(c[ix]@z["edge"].T)
    return p.forward(z,coeff,law,rate[ix],off[ix],rule,tt,slice(None))


def calc(k,z,h,q,c,data,rule,method):
    n=len(h)
    idx=p.RULES.index(rule)*4+3
    aux=data[:,idx,0]
    rate=aux[:,0];off=aux[:,2];edge=aux[:,3]
    if method=="published":
        # Diagnostic physical constants. Never supplied to the adaptive fit.
        rate=rate*0.+(.01 if k=="Disk"else .00025)
    if method=="loader":rate=rate*0.+(.01 if k=="Disk"else .0001)
    y=h.new_empty((len(h),17,437))
    for law in (0,1):
        active=torch.where(aux[:,1]==law)[0]
        if not len(active):continue
        for ix in active.split(80):
            y[ix]=simulated(z,c,ix,law,rule,rate,off,edge)
    dist=p.wall(k,z["xy"])
    step=torch.arange(13,19,device=y.device)-2
    packet=torch.cat([y[:,step-2,388:397],y[:,step-1,388:421],y[:,step,388:421]],2)
    cost,*_=p.curve(q,packet,dist[388:421])
    clock=cost.argmin(2)
    target=y[:,step,421:]-y[:,step-1,421:]
    hist=h[:,36:].reshape(-1,10,388)[:,1:]
    err=y[:,:9,:388]-hist
    keep=dist[:388]>=dist[:388].quantile(.68)
    rms=lambda v:v.square().mean((1,2)).sqrt().clamp_min(1.e-16)
    r=lambda err,x:rms(err[:,:,keep])/rms(x[:,:,keep])
    fields=torch.stack([r(err,hist),r(err.diff(dim=1),hist.diff(dim=1)),
        r(err[:,7:],hist[:,7:]),r(err[:,:1],hist[:,:1]),cost.amin(2).mean(1)],1)
    stats=dict(zip(("local","slope","predict","first","late"),fields.median(0).values.tolist()))
    return (target,clock+13,fields),stats


@torch.no_grad()
def run(root,home,i):
    k,mesh=f.JOBS[i]
    h,q,ref,c,info,raw=e.read(home,i%2)
    data=b.data(home,i%2,("aux",))[0]
    z=read(home,i)
    t=a.m.tick()
    vals=[];rows=[];tags=[]
    for kind,v in (("assembly",z),("nominal",ref)):
        for method in ("inferred","loader","published"):
            for rule in SPEC:
                out,stats=calc(k,v,h,q,c,data,rule,method)
                assert all(x.isfinite().all()for x in out)
                tags.append("_".join((kind,method,rule)))
                rows.append(dict(panel=k,mesh=mesh,kind=kind,method=method,rule=rule,**stats))
                vals.append(out)
            print(i,kind,method,round(a.m.tick()-t,2),flush=True)
    arrays={k:torch.stack(v,1).cpu().numpy()for k,v in zip(("pred","clock","criteria"),zip(*vals))}
    sha=save(root/f"{i}.npz",**arrays)
    ar.put(root/f"{i}.json",dict(assembly=ROOT,source=b.SOURCE,sha=sha,rows=rows,tags=tags,seconds=a.m.tick()-t))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[]
    for i in range(8):
        r=ar.get(root/f"{i}.json")
        assert r["assembly"]==ROOT and r["source"]==b.SOURCE and ar.stamp(root/f"{i}.npz")==r["sha"]
        rows+=r["rows"]
        files[str(i)]=r["sha"]
    table(root/"probe.csv",rows)
    for k in ("Disk","Elbow"):
        for typ in ("nominal","assembly"):
            for mode in ("inferred","loader","published"):
                v=min((g for g in rows if g["panel"]==k and g["kind"]==typ and g["method"]==mode),key=lambda g:g["local"])
                print(k,typ,mode,v["mesh"],v["rule"],*(round(v[t],9)for t in ("local","slope","first","late")))
    ar.put(root/"sealed.json",dict(assembly=ROOT,source=b.SOURCE,files=files,tags=r["tags"]))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["probe.csv","sealed.json"],"pack312_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
