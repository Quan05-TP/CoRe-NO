"""H314. Estimable finite response defects and independent packet scoring.

Infer time by evaluating the projected hypothesis and hold out one
interleaved fold of late sites at a time. Compare estimated-age errors
and centered signed contrasts. Never read the target stream.
"""
from pathlib import Path
import sys,numpy as np,torch
from . import transfer313 as t
from .registry import ar,save,table
from .report69 import archive
p=t.p
e=t.e
a=t.a
b=t.b
D=p.D
STAGE="condition314a"
JOBS=t.JOBS
MODES=("ZeroTransfer","Rate","Bulk","Boundary","Transfer","AllSites","Weak","Filtered","Projection","Stopped","Proxy","Balance","Certified")
FIELDS=("shape","full","ratio","delta","angle","gain","energy","contraction","radius","rad0","ambiguity","changed","upper","stationarity","relative","growth")
FOLDS=4
BUDGET=13.


def estimate(u,packet,dist,include):
    # Contrast and level at positions with large boundary clearance.
    mask=include&(dist>=dist[dist>1.e-6].quantile(.55))
    gate=torch.cat([mask[:9],mask,mask])
    diff=packet[:,None]-u[:,:,None]
    a=diff[...,gate].norm(dim=-1)/u[:,:,None,gate].norm(dim=-1).clamp_min(1.e-14)
    s=(diff[...,42:]-diff[...,9:42])[...,mask]
    r=(u[...,42:]-u[...,9:42])[...,mask]
    sc=s.norm(dim=-1)/r.norm(dim=-1)[:,:,None].clamp_min(1.e-14)
    return .90*a+.10*sc


def shrink(delta,S):
    return delta-(S@delta[...,None]).squeeze(-1)


def complete(h,q,k,mesh,state,rule,law,c):
    ref=mesh[0]
    dev=h.device
    size=len(h)
    contrast=t.center
    vec=lambda u:u.norm(dim=-1).clamp_min(1.e-15)
    nrm=h[:,36:].square().mean(1).sqrt().clamp_min(1.e-16)
    history=h[:,36:].reshape(-1,10,388)[:,1:]/nrm[:,None,None]
    q=q/nrm[:,None,None]
    fields=t.features(mesh,c,state,rule,law)
    fit,pkt,y=t.sample(fields/nrm[:,None,None,None])
    dist=p.wall(k,ref["xy"])
    d=dist[:388]
    u=dist[388:421]
    inner=d>=d.quantile(.68)
    held=(torch.arange(388,device=dev)%4==2)
    valid=held&inner
    train=(~held)&inner
    err=history-fit[...,0]
    bulk=fit[...,1:]
    clip=err[:,:,train].abs().flatten(1).median(1).values.clamp_min(1.e-10)
    energy=err[:,:,train].square().mean((1,2)).clamp_min(1.e-19)
    damp=(1.+(err/(5.*clip[:,None,None])).square()).rsqrt()
    keep=(d>1.e-6)&~held
    rj=torch.arange(t.WIDTH,device=dev)
    sites=torch.arange(33,device=dev)
    m=u>1.e-6
    useful=u>=u[m].quantile(.55)
    folds=sites[u.argsort(descending=True)]
    rank=torch.empty_like(folds)
    rank[folds]=sites
    curves=[]
    for fold in range(FOLDS):
        obs=rank%FOLDS!=fold
        curves.append(estimate(q,pkt[...,0],u,obs))
    curve=estimate(q,pkt[...,0],u,m)
    opt=curve.argmin(dim=2)
    cv=torch.stack(curves,2).argmin(dim=3)
    selected=t.unroll(y,opt)
    # Predict each nearby exterior sensor from a clock inferred without it.
    # Late packets are not used to estimate the residual parameters.
    rises=pkt[:,:,42:]-pkt[:,:,9:42]
    forecast=rises[torch.arange(size,device=dev)[:,None,None],cv[:,:,rank%FOLDS],sites]
    step=(q[...,42:]-q[...,9:42])[...,useful]
    base=forecast[...,useful,0]
    source=forecast[...,useful,1:]
    raw=selected[...,0]
    G=selected[...,1:]
    TT=G-G.mean(2,True)
    v=contrast(raw)
    preds=[];metrics=[];checks=[];details=[]
    for method in MODES:
        if method=="ZeroTransfer":cols=rj<0
        elif method=="Rate":cols=rj==0
        elif method=="Boundary":cols=rj>=7
        elif method=="Bulk":cols=rj<7
        else:cols=rj>=0
        if method=="AllSites":w=keep.double()[None,None].expand_as(err)
        elif method in ("Bulk","Rate","Weak"):w=damp*train
        else:w=damp*(train.double()+.08*(keep&~inner))
        A=(bulk*cols*w[...,None]).flatten(1,2)
        obs=(err*w).flatten(1)
        lam=energy*(.004 if method=="Weak"else 4.)+1.e-18
        est,S=t.head(A,obs,lam)
        rem=obs-(A@est[:,:,None]).squeeze(-1)
        E=est.square().sum(1)+rem.square().sum(1)/lam
        K=(A.mT@rem.unsqueeze(-1)).squeeze(-1)-lam[:,None]*est
        errK=K.norm(dim=1)/(A.mT@obs.unsqueeze(-1)).squeeze(-1).norm(dim=1).clamp_min(1.e-16)
        T=TT*cols
        U=(T@S[:,None]*T).sum((2,3)).clamp_min(0.).sqrt()
        U0=T.square().sum((2,3)).sqrt()
        # Trace is a safe, potentially loose upper bound on top eigenvalue
        # for the centered response. Report infeasibility separately.
        R=U*(BUDGET**2-E[:,None]).clamp_min(0.).sqrt()
        R0=BUDGET*U0
        U=U.clamp_min(1.e-18)
        contr=(1.-U/U0.clamp_min(1.e-18)).clamp_min(0.)
        if method in ("Filtered","Projection","Stopped"):est=shrink(est,S)
        delta=(G*cols@est[:,None,:,None]).squeeze(-1)
        late=(source*cols@est[:,None,:,None]).squeeze(-1)
        resid=(bulk*cols@est[:,None,:,None]).squeeze(-1)
        # The non-clock scores do not use the true age.
        hh=contrast(err[:,6:,valid].diff(dim=1)).flatten(1)
        gg=contrast(resid[:,6:,valid].diff(dim=1)).flatten(1)
        align=(hh*gg).sum(1)/(gg.square().sum(1)+1.e-22)
        z1=contrast(step-base);z2=contrast(late)
        amt=(z1*z2).sum(-1)/(z2.square().sum(-1)+1.e-22)
        gate=torch.ones_like(amt)
        if method=="Projection":gate=align[:,None].clamp(0,1.).expand_as(amt)
        if method=="Stopped":gate=(align[:,None]>.5).double().expand_as(amt)
        if method=="Proxy":gate=amt.clamp(0,1.)
        if method=="Balance":
            norm=lambda r:r.square().mean(-1)
            # Mix forecast and temporal residuals before shrinkage.
            aa=(hh*gg).mean(-1)[:,None]/norm(hh)[:,None].clamp_min(1.e-18)
            ab=(z1*z2).mean(-1)/norm(z1).clamp_min(1.e-18)
            bb=norm(gg)[:,None]/norm(hh)[:,None].clamp_min(1.e-18)+norm(z2)/norm(z1).clamp_min(1.e-18)
            gate=((aa+ab)/(bb+.015)).clamp(0.,1.)
        delta0=contrast(delta)
        rr=delta0.norm(dim=-1)
        # Hypercircle dual support in the actual proposed direction, rather
        # than a union of nodal intervals. Extra hidden defects not assumed.
        line=(T.mT@delta0.unsqueeze(-1)).squeeze(-1)
        width=((line*(S[:,None]@line.unsqueeze(-1)).squeeze(-1)).sum(-1).clamp_min(0.)*
               (BUDGET**2-E[:,None]).clamp_min(0.)).sqrt()
        product=rr.square()
        eta=(1.-width/product.clamp_min(1.e-32)).clamp(0,1.)
        eta=eta*(E<=BUDGET**2)[:,None]
        if method=="Certified":gate=eta
        pred=raw+gate[...,None]*delta
        sh=vec(z1-gate[...,None]*z2)/vec(contrast(step))
        full=vec(base+gate[...,None]*late-step)/vec(step)
        pay=2.*gate*(product-width)-gate.square()*product
        ave=(E<=BUDGET**2)[:,None]
        params=(sh,full,vec(delta0)/vec(v),rr,amt,gate,E,contr,R,R0,
                (cv!=opt[:,:,None]).double().mean(-1),(gate>0).double(),pay,errK,R/vec(v),ave.double().expand_as(full))
        metrics.append(torch.stack([u[:,None].expand(-1,2)if u.ndim==1 else u for u in params],2))
        preds.append(pred*nrm[:,None,None])
        if method=="Transfer":
            # Keep all clocks for the conditional envelope, reusing the
            # same history-only coefficients.
            allY=y[...,0]+(y[...,1:]@est[:,None,:,None]).squeeze(-1)
            J=y[...,1:]-y[...,1:].mean(2,True)
            sv=(J@S[:,None]*J).sum((2,3)).clamp_min(0.).sqrt()
            radii=sv*(BUDGET**2-E[:,None]).clamp_min(0.).sqrt()
            details=[allY*nrm[:,None,None],radii*nrm[:,None],curve,E]
    return (torch.stack(preds,2),torch.stack(metrics,2),opt+13,cv+13,*details)


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    mesh=[ref]+[a.load(home,k,m,e.SOURCE)for m in ("partial","graph")]
    start=a.m.tick()
    state,choice=t.profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in t.RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for ix in sel.split(72):
                val=complete(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix])
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","clock","cv","all","radii","curve","energy"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(MODES):
        obj=out["metrics"][:,:,j].reshape(-1,len(FIELDS))
        rows.append(dict(domain=k,version=version,mode=mode,clock=float((out["clock"]==np.array([13,14])).mean()),clockcv=float((out["cv"]==np.array([13,14])[None,:,None]).mean()),fraction=float((obj[:,-1]>0).mean()),movement=float((obj[:,5]>0).mean()),
              **dict(zip(FIELDS,np.median(obj,0).tolist()))))
    f=root/f"{i}.npz"
    sha=save(f,choice=choice.cpu().numpy(),**out)
    ar.put(f.with_suffix(".json"),dict(rows=rows,seconds=elapsed,source=b.SOURCE,sha=sha,domain=k,version=version))
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[];timing=[]
    for i in range(8):
        f=root/f"{i}.npz"
        r=ar.get(f.with_suffix(".json"))
        assert r["sha"]==ar.stamp(f)and r["source"]==b.SOURCE
        files[str(i)]=r["sha"]
        rows+=r.pop("rows");timing.append(r)
    for k in a.m.g.PANELS:
        for ver in t.HYPOS:
            arr=[t for t in rows if t["domain"]==k and t["version"]==ver]
            best=min(arr,key=lambda r:r["shape"])
            print(k,ver,best["mode"],*(round(x["shape"],9)for x in (arr[0],arr[2],arr[3],arr[4],arr[5],best)),arr[0]["clock"],arr[0]["clockcv"])
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=b.SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack314_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
