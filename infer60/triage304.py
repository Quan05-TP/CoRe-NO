"""H304. Identify the dynamical family using an initial-source lift.

Estimate order, a coordinate basis for the initial state, time offset and
propagation law independently for each trajectory. Frozen native locations.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import mesh303 as m,spectral302 as early
from .registry import ar,table,save
from .report69 import archive
D=torch.float64
INPUT="26bb3c7cbf1f87c2ce231134b4ce28f492acdc295db87dd577ab70f8274a3b04"
STAGE="scan304a"
JOBS=m.JOBS
SOURCES=tuple((p,k)for p,ks in (("diagonal",(4,6,8,10,12,14,15,16,17,18,20,24)),("square",(4,6,8,9,10,11,12)))for k in ks)
RATES=("wave","heat")
NAMES=("heat","wave")
FIELDS=("initial","sensors","order","rank","dup","train","hold","step","clock","law","scale","edge","profile")


def columns(p,k,device):
    if p=="diagonal":return 144+torch.arange(k,device=device)
    return torch.arange(144,device=device).reshape(12,12)[:k,:k].flatten()


def load(home,k,mesh,source):
    root=home/m.ROOT
    assert ar.stamp(root/"sealed.json")==source
    f=m.name(root,k,mesh)
    s=ar.load(f,ar.get(root/"sealed.json")["files"][f.name])
    return {k:torch.as_tensor(x,device="cuda",dtype=D)for k,x in s.items()}


def first(h,z):
    # Test whether the first history frame was stored twice at 36 sites.
    x=h[:,36:424]
    repeated=(h[:,:36]==x[:,:36]).all(1)
    norm=x.norm(dim=1).clamp_min(1.e-15)
    X=z["initial"][:388]
    models=[]
    coef=[]
    for mode,(p,k)in enumerate(SOURCES):
        v=columns(p,k,h.device)
        a=X[:,v]
        test=torch.arange(len(a),device=h.device)%5!=2
        gain=early.ridge(a[test],1.e-9)
        y=x[:,test]@gain.T
        r=(y@a[~test].T-x[:,~test]).norm(dim=1)/norm
        out=x@early.ridge(a,1.e-10).T
        residual=(x-out@a.T).norm(dim=1)/norm
        models.append(torch.stack([residual,r,r*0.+k,r*0.+len(v),repeated.double()],1))
        w=x.new_zeros((len(x),X.shape[1]))
        w[:,v]=out
        coef.append(w)
    rates=torch.stack(models,1)
    v=rates[:,:,0]+rates[:,:,1]+rates[:,:,3]*1.e-7
    valid=(rates[:,:,:2].amax(2)<2.e-5)
    rule=torch.where(valid.any(1,True),rates[:,:,3].masked_fill(~valid,1.e7),v)
    choice=rule.argmin(1)
    idx=torch.arange(len(h),device=h.device)
    return torch.stack(coef,1)[idx,choice],rates[idx,choice],choice


def sweep(z,h,c,state,mask):
    lam=z["rate"]
    X=z["projection"][:388]
    anchor=h[:,36:].reshape(len(h),10,388)
    dev=h.device
    time=torch.arange(1,10,device=dev,dtype=D)
    near=(X.abs().sum(1)>0)
    # Use spatially spread sites and independently score the final two times.
    check=near&mask
    target=anchor[:,1:,check]
    denom=target.flatten(1).norm(dim=1).clamp_min(1.e-14)
    I=torch.arange(len(h),device=dev)
    each=[]
    rvec=[]
    pad=torch.arange(9,device=dev)
    for law in NAMES:
        l0,h0=(1.e-6,.0025)if law=="heat"else(.0007,.06)
        r=torch.linspace(np.log(l0),np.log(h0),81,device=dev,dtype=D).exp()
        # Compute responses for every candidate source coordinate, at the
        # full native resolution, before fitting the propagation scale.
        for dt in (0.,1.):
            for chi in (0.,1.):
                for rate in r.split(6):
                    u=early.factors(lam,time+dt,rate,law)
                    basis=z["coeff"]+chi*z["edge"]
                    G=(X[check]@(u[:,:,:,None]*basis)).transpose(2,3)
                    # Batch by time and rate with identical source coefficients.
                    vals=(c@G.permute(2,0,1,3).flatten(1)).reshape(len(c),len(rate),9,-1)
                    res=vals-target[:,None]
                    train=res[:,:,:7].flatten(2).norm(dim=2)/denom[:,None]
                    test=res[:,:,7:].flatten(2).norm(dim=2)/denom[:,None]
                    delta=res.diff(dim=2).flatten(2).norm(dim=2)/denom[:,None]
                    total=train+.9*test+delta*.25
                    constants=torch.stack([rate*0+dt,rate*0+NAMES.index(law),rate,rate*0.+chi],1)
                    each.append(torch.cat([torch.stack([train,test,delta],2),
                                constants[None].expand(len(c),-1,-1),total[:,:,None]],2))
    out=torch.cat(each,1)
    best=out[I,out[:,:,-1].argmin(1)]
    return torch.cat([state,best],1),out

@torch.no_grad()
def run(root,home,i,source):
    k,mesh=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    z=load(home,k,mesh,source)
    h,q=early.inputs(home,k,INPUT)
    t=m.tick()
    c,r,a=first(h,z)
    print("source",i,torch.bincount(a,minlength=len(SOURCES)).tolist(),r.median(0).values,flush=True)
    mask=torch.arange(388,device=h.device)%4!=2
    info,record=sweep(z,h,c,r,mask)
    assert info.isfinite().all()and info.shape==(len(h),len(FIELDS))
    seconds=m.tick()-t
    print(k,mesh,info.median(0).values.tolist(),seconds,flush=True)
    f=root/f"{i}.npz"
    sha=save(f,info=info.cpu().numpy(),beta=c.cpu().numpy(),choice=a.cpu().numpy(),full=record.cpu().numpy())
    rows=[]
    for j,law in enumerate(NAMES):
        jj=record[0,:,4]==j
        records=record[:,jj]
        est=records[torch.arange(len(h),device=h.device),records[:,:,-1].argmin(1)]
        rows.append(dict(panel=k,mesh=mesh,law=law,chosen=int((info[:,9]==j).sum()),
            initial=float(info[:,0].median()),cv=float(info[:,1].median()),order=float(info[:,2].median()),
            rank=float(info[:,3].median()),repeat=int(info[:,4].sum()),clock=float(est[:,3].mean()),
            correction=float(est[:,6].mean()),rate=float(est[:,5].median()),cost=float(est[:,7].median()),
            train=float(est[:,0].median()),hold=float(est[:,1].median()),slope=float(est[:,2].median()),seconds=seconds))
    ar.put(f.with_suffix(".json"),dict(sha=sha,input=INPUT,src=source,rows=rows))
    print("end",i,flush=True)


def seal(root,home,source):
    data=[];files={}
    for i in range(8):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert (meta["input"],meta["src"],ar.stamp(f))==(INPUT,source,meta["sha"])
        data+=meta["rows"]
        files[str(i)]=meta["sha"]
    table(root/"fits.csv",data)
    ar.put(root/"sealed.json",dict(files=files,input=INPUT,src=source,info=FIELDS))
    for row in data:
        if row["chosen"]:print(*[row[k]for k in "panel mesh law chosen rate hold cost".split()])
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["fits.csv","sealed.json"],"pack304_")


if __name__=="__main__":
    name,path,i,key=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path),key)
    else:run(Path(name),Path(path),int(i),key)
