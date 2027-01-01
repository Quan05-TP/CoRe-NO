"""H328. Independently test for excessive finite element dispersion.

A smooth unrestricted reference and a reference with the same time
rule only use the known sine class. Check the direction of each
correction against early differences, strict spatial hold-out, and
deep sites in the late packet, without access to target fields.
"""
import numpy as np,torch,sys
from pathlib import Path
from . import shield326 as s
from .registry import ar,save,table
from .report69 import archive
p,m,t,b,e,a,D=s.p,s.m,s.t,s.b,s.e,s.a,s.D
C=t.center
v=s.v
STAGE="bulk328a"
JOBS=t.JOBS
MODES=("Profile","Decimal","Plane","Time","Local","Slope","Near","Fit","Early","Stable","Weak","Slow","Median","Consensus","Nominal")
FIELDS=("inner","external","direction","future","late","deep","raw","clock","move","amplitude","innerRatio","hessian","noise")
SOURCE="bc53d66dbb1dfdb07779f59c656b5c8d5997c4a74fb9ee8d6f39d6841d6d00e1"

def wave(c):
    freq=torch.arange(1.,25.,device=c.device,dtype=D)
    u,v=torch.meshgrid(freq[:12],freq[:12],indexing="ij")
    f1,f2=torch.cat([u.flatten(),freq])*np.pi,torch.cat([v.flatten(),freq])*np.pi
    return f1.square()+f2.square()


def predict(h,q,k,ref,c,law,state,rule,base):
    z=ref
    co=c@z["coeff"].T+state[:,3:4]*(c@z["edge"].T)
    steps=torch.arange(2.,19.,device=c.device,dtype=D)
    time=steps[None]-1.+state[:,2:3]
    r=state[:,0]
    profile=p.forward(z,co,law,r,state[:,2],rule,steps,slice(None))
    r0=10.**r.log10().round()
    # Counterfactual infinite homogeneous line extended in two dimensions.
    # Sine products have analytical frequencies. Ignore the wall only in
    # this diagnostic. No claim that the generated labels obey this model.
    freq=wave(c)
    def line(vel,name):
        G=p.evolve(freq,vel,law,name,time)
        return (G*c[:,None])@z["initial"].T
    plane=line(r0,"exact")
    discrete=line(r0,"step5"if law else "step2")
    near=line(r,rule)
    y=h[:,36:].reshape(-1,10,388)[:,1:]
    wall=p.wall(k,z["xy"])
    x=wall[:388]
    rho=wall[388:421]
    inner=x>=x.quantile(.68)
    test=x>=x.quantile(.86)
    train=inner&~test
    peak=rho>=rho[rho>1.e-6].quantile(.73)
    good=rho>=rho[rho>1.e-6].quantile(.55)
    shard=rho>1.e-6
    rms=lambda u:u.flatten(1).norm(dim=1).clamp_min(1.e-18)
    def fit(idx,comparison,bare,diff=False):
        delta=comparison[:,:7,:388][:,:,idx]-bare[:,:7,:388][:,:,idx]
        truth=y[:,:7,idx]-bare[:,:7,:388][:,:,idx]
        if diff:delta,truth=delta.diff(dim=1),truth.diff(dim=1)
        coeff=(delta*truth).sum((1,2))/rms(delta).square()
        return coeff.clamp(-1.,1.)
    def blend(base,other,A):
        return base+(other-base)*A[:,None,None]
    w=fit(train,discrete,base)
    slope=fit(train,discrete,base,True)
    val=fit(test,discrete,base,True)
    early=fit(inner,plane,base)
    raw=fit(inner,discrete,base)
    med=torch.stack([w,slope,val],1).median(1).values
    st=torch.where(w*slope>0.,w.sign()*torch.minimum(w.abs(),slope.abs()),0.)
    ok=torch.where(slope*val>0.,val.sign()*torch.minimum(val.abs(),slope.abs()),0.)
    beta=fit(train,near,profile)
    al=.10
    fields=torch.stack([profile,base,plane,discrete,blend(base,discrete,w),blend(base,discrete,slope),near,
        blend(profile,near,beta),blend(base,plane,early),blend(base,discrete,st),blend(base,discrete,al*w),
        blend(base,discrete,raw),blend(base,discrete,med),blend(base,discrete,ok),blend(base,discrete,w*0.+.01)],-1)
    H,P,Y=t.sample(fields)
    cost=m.l.estimate(q,P[...,1],rho,shard&~peak)
    age=cost.argmin(2)
    full=m.l.estimate(q,P[...,1],rho,shard).argmin(2)
    pr=t.unroll(Y,full).transpose(2,3)
    pk=t.unroll(P,age).transpose(2,3)
    de=pk[:,:,:,42:]-pk[:,:,:,9:42]
    tr=q[:,:,None,42:]-q[:,:,None,9:42]
    err=H.permute(0,3,1,2)-y[:,None]
    ratio=lambda d,x:v(C(d))/v(C(x))
    def measure(sl,mask,diff=False):
        r=err[:,:,sl,mask]
        x=y[:,None,sl,mask]
        if diff:r=r.diff(dim=2);x=x.diff(dim=2)
        return v(r.flatten(2))/v(x.flatten(2))
    # How much is the leading discrepancy altered as Laplacian vanishes?
    axes=(c*freq)@z["initial"][:388].T
    # Sine lift approximates the time-zero Laplacian with analytic sign.
    low=axes[:,inner].abs()<=axes[:,inner].abs().quantile(.20,dim=1,keepdim=True)
    delta=H[:,0,inner,3]-H[:,0,inner,1]
    actual=y[:,0,inner]-H[:,0,inner,1]
    def agreement(mask):
        X=delta*mask
        Y=actual*mask
        return (X*Y).sum(1)/v(X)/v(Y)
    shape=ratio(de-tr,tr)
    d0=pr-pr[:,:,1:2]
    est=Y.transpose(2,3)
    amp=v(est-est[:,:,1:2])/v(est[:,:,1:2])
    amp=amp.mean(1)
    direction=agreement(torch.ones_like(low))
    earlyErr=measure(slice(0,6),train,True)
    innerErr=measure(slice(0,9),inner)
    extErr=measure(slice(0,9),train)
    future=measure(slice(6,9),test,True)
    deep=ratio((de-tr)[...,peak],tr[...,peak])
    vals=(innerErr[:,None],extErr[:,None],direction[:,None,None],future[:,None],
          ratio((de-tr)[...,good],tr[...,good]),deep,v((de-tr)[...,peak])/v(tr[...,peak]),
          (age==full).double()[...,None],v(C(d0))/v(C(pr[:,:,1:2])),amp[:,None],
          (earlyErr/earlyErr[:,1:2].clamp_min(1.e-19))[:,None],agreement(low)[:,None,None],w[:,None,None])
    return pr,torch.stack([v.expand_as(shape)for v in vals],3),torch.stack([full+13,age+13],-1)


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    rt=home/s.u.r.STAGE
    assert ar.stamp(rt/"sealed.json")==s.u.SOURCE
    f=ar.load(rt/f"{i%2}.npz",ar.get(rt/"sealed.json")["files"][str(i%2)])
    assert f["usable"].all()
    base=torch.as_tensor(f["base"],device="cuda")
    start=a.m.tick()
    state,choice=t.profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in t.RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for jx,ix in enumerate(sel.split(32)):
                val=predict(h[ix],q[ix],k,ref,c[ix],law,state[ix],rule,base[ix])
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","clock"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(MODES):
        obj=out["metrics"][:,:,j].reshape(-1,len(FIELDS))
        rows.append(dict(domain=k,version=version,mode=mode,exact=float((out["clock"][:,:,0]==np.array([13,14])).mean()),clockcv=float((out["clock"][:,:,1]==np.array([13,14])).mean()),closer=float((obj[:,10]<1.-1.e-8).mean()),movement=float((obj[:,8]>1.e-10).mean()),
              **dict(zip(FIELDS,np.median(obj,0).tolist()))))
    f=root/f"{i}.npz"
    sha=save(f,choice=choice.cpu().numpy(),**out)
    ar.put(f.with_suffix(".json"),dict(rows=rows,seconds=elapsed,source=SOURCE,sha=sha,domain=k,version=version))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[];timing=[]
    for i in range(8):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f)and r["source"]==SOURCE
        files[str(i)]=r["sha"]
        rows+=r.pop("rows");timing.append(r)
    for k in a.m.g.PANELS:
        for ver in t.HYPOS:
            arr=[t for t in rows if t["domain"]==k and t["version"]==ver]
            best=min(arr,key=lambda r:r["deep"])
            print(k,ver,best["mode"],*(round(x["deep"],9)for x in (arr[0],arr[1],arr[2],arr[3],best)),*(round(arr[3][q],7) for q in ("direction","hessian","noise","clockcv")))
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack328_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
