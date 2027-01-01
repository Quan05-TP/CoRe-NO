"""H313. Transfer estimable response defects to a hidden patch.

Construct joint measurement and target contrasts. Include an edge-load
factor, a mass perturbation, frequency dispersion, memory decay, startup
phase and evolution-scale directions. Test transport to withheld exterior
sites before scoring the protected targets. No truths or public IDs.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import probe308 as b,swap310 as sw
from .registry import ar,table,save
from .report69 import archive
p=b.p
e=p.e
a=e.a
D=p.D
STAGE="transfer313a"
RULES=("exact","step2","step3","step4","step5","step6","step8","step10","mid5","mid10")
VARIANTS=("identity","scale","bulk","edge","both","all","sparse","weak","filtered","project","reject")
NAMES=("rate","startup","decay","dispersion","gain","mass","graph","edgeLoad","edgeFlux","edgeSteady")
WIDTH=len(NAMES)
# Absence of transfer, full-data regression, interior-only and hybrid.
METRICS=("level","delta","shape","late","correction","variance","gain","nuisance","norm","stationarity")
HYPOS=("robust","inner","temporal","auto")
JOBS=tuple((k,j)for j in HYPOS for k in a.m.g.PANELS)


def profile(u,version):
    # Only history enters. Do not rank by the late packet used below for the
    # independent new-site contrast diagnostic. Stable candidates only.
    n=len(u)
    R=4*torch.as_tensor([p.RULES.index(v)for v in RULES],device=u.device)
    j=R[:,None]+torch.arange(4,device=u.device)
    x=u[:,j,0]
    act=x[...,4]>0
    quality=x[...,9]*.6+x[...,7]*.2+x[...,6]*.2
    if version=="temporal":quality=x[...,6]
    if version in ("inner","robust"):act=act&(j%4==(1 if version=="inner"else 3))
    z=quality.masked_fill(~act,torch.inf).flatten(1)
    best=z.argmin(1)
    choice=j.flatten()[best]
    idx=torch.arange(n,device=u.device)
    assert torch.isfinite(z.amin(1)).all()
    return u[idx,choice,0],choice


def features(mesh,c,state,rule,law):
    ref,alt,gph=mesh
    steps=torch.arange(2.,19.,device=c.device,dtype=D)
    r=state[:,0]
    t=steps[None]-1.+state[:,2:3]
    chi=state[:,3,None]
    cat=[]
    def calc(z,co,rate=r,time=t):
        E=p.evolve(z["rate"],rate,law,rule,time)
        return (co[:,None]*E)@z["projection"].T
    src=lambda z:c@z["coeff"].T+chi*(c@z["edge"].T)
    co=src(ref)
    y=calc(ref,co)
    cat.append(y)
    # Each column is a measurable perturbation and its full response.
    # The scale is fixed before sensing the local residuals.
    cat.append((calc(ref,co,r*1.0001)-y)*25.)
    # One-step phase direction from central differences of the trajectory.
    sec=torch.cat([(c@ref["initial"].T)[:,None],y,y[:,[-1]]],1)
    diff=sec[:,2:]-sec[:,:-2]
    diff[:,-1]=2.*(y[:,-1]-y[:,-2])
    cat.append(diff*.005)
    cat.append(y*(t[:,:,None]*.0002))
    cat.append((sec[:,2:]+sec[:,:-2]-2.*y)*.01)
    cat.append(.0005*y)
    cat.append((calc(alt,src(alt))-y)*.10)
    cat.append((calc(gph,src(gph))-y)*.10)
    load=c@ref["edge"].T
    flux=c@ref["force"].T
    cat.append(calc(ref,load))
    temp=flux/ref["rate"][None]
    cat.append(calc(ref,temp))
    cat.append((temp@ref["projection"].T)[:,None].expand_as(y))
    v=torch.stack(cat,-1)
    assert v.shape[-1]==WIDTH+1 and v.isfinite().all()
    return v


def sample(v):
    age=torch.arange(13,19,device=v.device)-2
    h=v[:,:9,:388]
    packet=torch.cat([v[:,age-2,388:397],v[:,age-1,388:421],v[:,age,388:421]],2)
    y=v[:,age,421:]-v[:,age-1,421:]
    return h,packet,y


def unroll(x,k):
    # Select the k-th frame independently for each packet; rows never share
    # fitted parameters. No access to the other packet's selected time.
    return x[torch.arange(len(k),device=x.device)[:,None],k]


def head(A,r,lam):
    # Solve the ridge KKT system on each record. Hypercircle tests use
    # un-normalized physical directions with isotropic coefficient bound.
    n=A.shape[-1]
    M=A.mT@A
    s=torch.eye(n,device=A.device,dtype=A.dtype)
    C=torch.linalg.inv(M+lam[...,None,None]*s)
    z=(C@(A.mT@r.unsqueeze(-1))).squeeze(-1)
    return z,lam[...,None,None]*C


def center(t):return t-t.mean(-1,True)


def correct(k,z,h,q,fields,state):
    n=len(h);dev=h.device
    coords=p.wall(k,z["xy"])
    history=h[:,36:].reshape(n,10,388)[:,1:]
    rms=history.square().mean((1,2)).sqrt().clamp_min(1.e-14)
    fit,pkt,y=sample(fields/rms[:,None,None,None])
    inp=history/rms[:,None,None]
    late=q/rms[:,None,None]
    err=inp-fit[...,0]
    # Keep a disjoint set of locations to test the correction. The source
    # and the nominal propagator were inferred earlier from original history.
    site=torch.arange(388,device=dev)
    d=coords[:388]
    deep=(d>=d.quantile(.68))
    held=(site%4==2)&deep
    inner=(site%4!=2)&deep
    near=coords[388:421]
    far=near>=near[near>1.e-6].quantile(.72)
    clk=(near>=near[near>1.e-6].quantile(.30))&~far
    fmask=torch.cat([clk[:9],clk,clk])
    cost=(pkt[:,None,:,:,0]-late[:,:,None])[...,fmask].square().mean(-1)
    age=cost.argmin(2)
    clock=cost.sort(2).values
    # Never use the deepest late sites for correction or clock inference.
    late_pr=unroll(pkt,age)
    y=unroll(y,age)
    slope=late_pr[...,42:,:]-late_pr[...,9:42,:]
    ground=late[...,42:]-late[...,9:42]
    h0=fit[...,1:]
    energy=err[:,:,inner].square().mean((1,2)).clamp_min(1.e-19)
    # Robust scale estimation. Out-of-domain values enter an edge model.
    distance=coords[:388]
    clip=err[:,:,inner].abs().flatten(1).median(1).values.clamp_min(1.e-10)
    damp=(1.+(err/(clip[:,None,None]*5.)).square()).rsqrt()
    eligible=(distance>1.e-6)&(site%4!=2)
    dims=torch.arange(WIDTH,device=dev)
    extras=[];outputs=[];metrics=[];cert=[]
    for mode in VARIANTS:
        gain=1.
        if mode=="identity":cols=dims<0
        elif mode=="scale":cols=dims==0
        elif mode=="bulk":cols=dims<7
        elif mode=="edge":cols=dims>=7
        elif mode=="sparse":cols=(dims<3)|(dims==5)
        else:cols=dims>=0
        w=damp*inner
        if mode=="all":w=eligible.double()[None,None].expand_as(err)
        elif mode in ("both","edge","filtered","project","reject"):
            w=damp*(inner.double()+.08*(eligible&~inner))
        elif mode=="weak":gain=.001
        feat=h0*cols
        A=(feat*w[:,:,:,None]).flatten(1,2)
        obs=(err*w).flatten(1)
        lam=energy*gain*4.+1.e-18
        delta,S=head(A,obs,lam)
        if mode in ("filtered","project","reject"):
            # Apply one additional spectral filter only on weakly constrained
            # directions, keeping fully resolved corrections unchanged.
            delta=delta-(S@delta.unsqueeze(-1)).squeeze(-1)
        rel=(feat@delta[:,None,:,None]).squeeze(-1)
        pred=fit[...,0]+rel
        dy=(y[...,1:]*cols@delta[:,None,:,None]).squeeze(-1)
        dx=(slope[...,1:]*cols@delta[:,None,:,None]).squeeze(-1)
        hind=(pred-inp)[:,6:,held]
        truth=inp[:,6:,held]
        v=lambda e,t:e.flatten(1).norm(dim=1)/t.flatten(1).norm(dim=1).clamp_min(1.e-14)
        val=v(hind,truth)
        sh=v(center(hind.diff(dim=1)),center(truth.diff(dim=1)))
        dd=v(hind.diff(dim=1),truth.diff(dim=1))
        if mode=="identity":
            ref_sh=sh
            ref_val=val
        gate=torch.ones(n,device=dev,dtype=D)
        if mode=="reject":gate=((sh<ref_sh)&(val<ref_val)).double()
        if mode=="project":
            # Select a one-dimensional shrinkage coefficient by predicting
            # unsampled positions of the history, with a stable denominator.
            a1=center(err[:,6:,held].diff(dim=1)).flatten(1)
            b1=center(rel[:,6:,held].diff(dim=1)).flatten(1)
            gate=((a1*b1).sum(1)/(b1.square().sum(1)+1.e-20)).clamp(0,1.)
        dy=dy*gate[:,None,None]
        dx=dx*gate[:,None,None]
        corr=center(dy).norm(dim=2)
        pred=y[...,0]+dy
        check=(slope[...,0]+dx-ground)[...,far]
        # Center over the withheld positions only.
        check=center(check)
        denom=center(ground[...,far]).norm(dim=-1).clamp_min(1.e-12)
        unobserved=check.norm(dim=-1)/denom
        target=(y[...,1:]*cols)
        T=target-target.mean(-2,True)
        var=(T@S[:,None]*T).sum((2,3)).clamp_min(0.).sqrt()
        gainobs=(T.square().sum((2,3)).sqrt()-var).clamp_min(0.)
        flo=delta[:,7:].norm(dim=-1)
        nad=delta.norm(dim=-1)
        qK=obs-(A@delta[:,:,None]).squeeze(2)
        lamS=(A.mT@qK.unsqueeze(-1)).squeeze(-1)-lam[:,None]*delta
        defect=lamS.norm(dim=1)/(A.mT@obs.unsqueeze(-1)).squeeze(-1).norm(dim=1).clamp_min(1.e-16)
        vals=(val,dd,sh,unobserved,corr,var,gainobs,flo,nad,defect)
        metrics.append(torch.stack([v[:,None].expand(-1,2)if v.ndim==1 else v for v in vals],2))
        outputs.append(pred*rms[:,None,None])
        extras.append(gate)
        if mode=="both":
            qmin=nad.square()+qK.square().sum(1)/lam
            # Store only quantities of the conditional joint ellipsoid for
            # the unfiltered solution. No population calibration.
            cert=[qmin[:,None].expand(-1,2),var*rms[:,None],energy[:,None].expand(-1,2),
                  clock[:,:,0],clock[:,:,1],(T.square().sum((2,3)).sqrt()*rms[:,None])]
    return torch.stack(outputs,2),torch.stack(metrics,2),torch.stack(extras,1),age+13,torch.stack(cert,2)


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    mesh=[ref]+[a.load(home,k,m,e.SOURCE)for m in ("partial","graph")]
    start=a.m.tick()
    state,choice=profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for ix in sel.split(72):
                z=features(mesh,c[ix],state[ix],rule,law)
                val=correct(k,ref,h[ix],q[ix],z,state[ix])
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","gates","clock","cert"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(VARIANTS):
        obj=out["metrics"][:,:,j].reshape(-1,len(METRICS))
        rows.append(dict(domain=k,version=version,mode=mode,gate=out["gates"][:,j].mean().item(),
              **dict(zip(METRICS,np.median(obj,0).tolist()))))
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
        for ver in HYPOS:
            arr=[t for t in rows if t["domain"]==k and t["version"]==ver]
            best=min(arr,key=lambda r:r["late"])
            print(k,ver,best["mode"],*(round(t["late"],9)for t in (arr[0],arr[2],arr[3],arr[4],arr[5],best)))
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=b.SOURCE,modes=VARIANTS,metrics=METRICS,versions=HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack313_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
