"""H317. Learn a discrepancy in the propagation transfer function.

Response directions vary jointly in space and time with the lifted
source. No fitted coefficient is shared between trajectories. Entire
groups of late sensors are held out of clock identification, calibration
and any adaptive choices in exterior cross-validation.
"""
from pathlib import Path
import sys,numpy as np,torch
from . import condition314 as l
from .registry import ar,save,table
from .report69 import archive
p,t,e,a,b,D=l.p,l.t,l.e,l.a,l.b,l.D
JOBS=t.JOBS
STAGE="spectra317a"
BASE=t.NAMES
MORE=("reaction","attenuation","velocity","dispersion2","startup2","velocity2","effective",
      "low","mid","high","elliptic","projection","smooth","small","medium","fast","late",
      "linear","curvature","initialPole")
FIT=("Anchor","Isotropic","Full","NoEdge","Reaction","Frequency","Low","Conservative","Robust","All","Derivative","Unregularized","Damped","Tangent")
ADAPT=("CV","Mix","Fold","Direction","Safe","Shared","Dual")
MODES=FIT+ADAPT
NAMES=BASE+MORE
FIELDS=("shape","raw","level","change","clock","ratio","train","horizon","held","val","correction","angle","fit")
FOLDS=4


def spectral(mesh,c,state,rule,law):
    z=mesh[0]
    f=t.features(mesh,c,state,rule,law)
    u=f[...,0]
    steps=torch.arange(2.,19.,device=c.device,dtype=D)
    time=steps[None]-1.+state[:,2:3]
    rate=state[:,0]
    lam=z["rate"]
    co=c@z["coeff"].T+state[:,3:4]*(c@z["edge"].T)
    P=z["projection"].T
    def evolve(r,T=time):
        return p.evolve(lam,r,law,rule,T)
    K=evolve(rate)
    # Frechet derivatives with respect to log rate, absolute phase and
    # a scalar reaction term in the generator. Smooth frequency directions.
    J=(evolve(rate*1.000001)-K)*1.e6
    # At the last step of a rational even-order midpoint method the
    # rounded time has zero derivative. Use the centered discrete slope.
    diff=.5*(evolve(rate,time+1.)-evolve(rate,time-1.))
    q=lam/500.
    v=q/(1.+q)
    g=lambda X,w:((co*w)[:,None]*X)@P
    slope=lambda w:g(J,w)*.0005
    flux=lambda w:g(diff,w)*.002
    init=lambda w:g(K,w)*.00015
    # Galerkin residual of the lifted sine source in the native metric.
    m=torch.arange(1.,25.,device=c.device,dtype=D)
    nu=torch.cat([(m[:12,None].square()+m[None,:12].square()).flatten(),2.*m.square()])*(np.pi**2)
    lap=(c*nu)@z["coeff"].T
    defect=co-lap/lam
    miss=lambda w:((defect*w)[:,None]*(K-1.))@P
    deriv=J/torch.where(time[:,:,None]>0.,time[:,:,None],1.)
    # Both very long and very short wave components. Lambda=0 is absent.
    temp=time[:,:,None]
    osc=1./(1.+lam/6000.)
    col=[slope(1./q),g(deriv,1./q)*.001,flux(1./q),slope(v),
         flux(v),flux(osc),slope(1.-osc),
         init(1.-v),init(v*osc),init(1.-osc),miss(1.)*.02,miss(osc)*.02,
         miss(1.-v)*.02,slope(1./(1.+q*.1)),slope(v*(1.-v)),
         slope((1.-osc).square()),g(J,1./q)*temp*.00002,
         u*temp*.00001,u*temp.square()*.000001,init(1./q)]
    out=torch.cat([f,torch.stack(col,-1)],-1)
    assert out.shape[-1]==len(NAMES)+1 and out.isfinite().all()
    return out

def residuals(x,H,dist):
    # Do not use q in any fit. Of the 388 fixed sensors reserve a late
    # validation band for shrinkage. Upstream model sees the history.
    B=H[...,1:]
    e=x-H[...,0]
    deep=dist>=dist.quantile(.68)
    mask=(torch.arange(388,device=x.device)%4!=2)
    keep=deep&mask
    val=deep&~mask
    med=e[:,:,keep].abs().flatten(1).median(1).values.clamp_min(1.e-9)
    energy=e[:,:,keep].square().mean((1,2)).clamp_min(1.e-18)
    weight=(1.+(e/(med[:,None,None]*5.)).square()).rsqrt()
    shield=keep.double()+.08*(mask&~deep&(dist>1.e-6))
    col=torch.arange(len(NAMES),device=e.device)
    bank=[];rows=[];held=[]
    for method in FIT:
        use=col>=0
        if method=="Anchor":use=col<0
        if method=="Isotropic":use=col<10
        if method=="NoEdge":use=(col<7)|(col>=10)
        if method=="Reaction":use=(col<3)|((col>=10)&(col<14))
        if method=="Frequency":use=(col==0)|((col>=10)&(col<20))
        if method=="Low":use=(col<3)|((col>=10)&(col<15))|((col>=26)&(col<29))
        if method=="Tangent":use=(col<7)|((col>=20)&(col<23))
        m=weight*shield
        if method=="Robust":m=weight.square()*keep
        if method=="All":m=(mask&(dist>1.e-6))[None,None].double().expand_as(e)
        A=(B*use*m[...,None]).flatten(1,2)
        b0=(e*m).flatten(1)
        if method=="Derivative":
            A=torch.cat([A,(B.diff(dim=1)*use*m[:,1:,:,None]).flatten(1,2)*3.],1)
            b0=torch.cat([b0,(e.diff(dim=1)*m[:,1:]).flatten(1)*3.],1)
        damp={"Conservative":128.,"Unregularized":.0004}.get(method,4.)
        lam=(damp*energy).clamp_min(1.e-17)
        w,S=t.head(A,b0,lam)
        if method=="Damped":w=l.shrink(w,S)
        w=w*use
        corr=(B@w[:,None,:,None]).squeeze(-1)
        rel=lambda v:v.flatten(1).norm(dim=1).clamp_min(1.e-16)
        def score(sites,start,end):
            z=x[:,start:end,sites]
            u=(e-corr)[:,start:end,sites]
            return rel(t.center(u.diff(dim=1)))/rel(t.center(z.diff(dim=1)))
        rows.append(torch.stack([score(keep,0,7),score(keep,6,9),score(val,0,9),score(val,6,9)],-1))
        bank.append(w)
        held.append(t.center(corr[:,5:,val].diff(dim=1)).flatten(1))
    return torch.stack(bank,1),torch.stack(rows,1),torch.stack(held,1),t.center(e[:,5:,val].diff(dim=1)).flatten(1)


def decide(mask,base,late,q,conf,history,truth):
    # Inputs for a particular clock and an allowed set of sites. All
    # scores here are computed from non-held observations.
    base=t.center(base[...,mask])
    S=t.center(late[...,mask])
    y=t.center(q[...,mask])-base
    def norm(u):return u.norm(dim=-1).clamp_min(1.e-15)
    scores=norm(y[:,:,None]-S)/norm(y)[:,:,None]
    denom=conf[:,:1,:].clamp_min(1.e-12)
    h=(conf/denom)[...,1:].mean(-1)
    both=.5*scores+.5*h[:,None]
    multi=torch.softmax(-20.*both,-1)
    E=torch.eye(len(FIT),device=y.device,dtype=D)
    idx=FIT.index("Full")
    v=S[:,:,idx]
    a=lambda f,g:(f*g).sum(-1)/g.square().sum(-1).clamp_min(1.e-27)
    w=a(y,v).clamp(0.,1.)
    h0=a(truth,history[:,idx]).clamp(0.,1.)
    mask0=(h[:,idx,None]<1.)&(scores[:,:,idx]<1.)
    def one(v):return v[...,None]*E[idx]+(1.-v[...,None])*E[0]
    return torch.stack([E[both.argmin(-1)],multi,E[scores.argmin(-1)],one(w),one(mask0.double()),
            one(h0[:,None].expand_as(w)),one(torch.minimum(w,h0[:,None]))],2)

def complete(h,q,k,mesh,state,rule,law,c):
    z=mesh[0]
    dev=h.device
    n=len(h)
    scale=h[:,36:].square().mean(1).sqrt().clamp_min(1.e-16)
    fields=spectral(mesh,c,state,rule,law)/scale[:,None,None,None]
    H,P,Y=t.sample(fields)
    dist=p.wall(k,z["xy"])
    x=h[:,36:].reshape(-1,10,388)[:,1:]/scale[:,None,None]
    q=q/scale[:,None,None]
    w,cv,test,truth=residuals(x,H,dist[:388])
    u=dist[388:421]
    good=u>=u[u>1.e-6].quantile(.55)
    rank=u.argsort(descending=True).argsort()
    obs=q[...,42:]-q[...,9:42]
    pred=[];clocks=[];weights=[]
    ref=obs.new_zeros(n,2,len(MODES),33)
    save=ref.clone()
    for fold in range(FOLDS+1):
        allow=rank%FOLDS!=fold
        use=allow&good
        sel=l.estimate(q,P[...,0],u,allow).argmin(-1)
        selP=t.unroll(P,sel)
        v=selP[...,42:,:]-selP[...,9:42,:]
        base=v[...,0]
        S=w[:,None]@v[...,1:].mT
        M=decide(use,base,S,obs,cv,test,truth)
        W=torch.cat([w[:,None].expand(-1,2,-1,-1),M@w[:,None]],2)
        clocks.append(sel+13)
        if fold<FOLDS:
            candidate=base[:,:,None]+W@v[...,1:].mT
            level=selP[:,:,None,42:,0]+W@selP[...,42:,1:].mT
            ref[...,~allow]=candidate[...,~allow]
            save[...,~allow]=level[...,~allow]
        else:
            Y0=t.unroll(Y,sel)
            result=Y0[:,:,None,:,0]+W@Y0[...,1:].mT
            coef=W
    clk=torch.stack(clocks,2)
    vec=lambda v:v.norm(dim=-1).clamp_min(1.e-15)
    cmp=lambda a,b:vec(a-b)/vec(b)
    actual=obs[:,:,None,good]
    est=ref[...,good]
    shape=cmp(t.center(est),t.center(actual))
    raw=cmp(est,actual)
    level=cmp(save[...,good],q[:,:,None,42:][...,good])
    err0=t.center(actual-est[:,:,:1])
    corr=t.center(est-est[:,:,:1])
    advantage=(corr*err0).sum(-1)/(vec(corr)*vec(err0))
    delta=cmp(t.center(result),t.center(result[:,:,:1]))
    fit=coef.norm(dim=-1)
    diag=(clk[:,:,:4]!=clk[:,:,4:]).double().mean(2,True).expand_as(fit)
    move=vec(corr)/vec(t.center(actual))
    full=torch.cat([cv[:,None].expand(-1,2,-1,-1),M@cv[:,None]],2)
    # Last four history fields for convex mixtures are weighted proxies.
    r=vec(t.center(est-actual))/vec(err0)
    record=(shape,raw,level,r,diag,delta,*full.unbind(3),move,advantage,fit)
    return result*scale[:,None,None,None],torch.stack(record,-1),clk[:,:,4],clk[:,:,:4],coef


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
            for ix in sel.split(48):
                val=complete(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix])
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","clock","cv","coef"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(MODES):
        obj=out["metrics"][:,:,j].reshape(-1,len(FIELDS))
        rows.append(dict(domain=k,version=version,mode=mode,hit=float((out["clock"]==np.array([13,14])).mean()),clockcv=float((out["cv"]==np.array([13,14])[None,:,None]).mean()),closer=float((obj[:,3]<1.).mean()),movement=float((obj[:,5]>1.e-10).mean()),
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
            print(k,ver,best["mode"],*(round(x["shape"],9)for x in (arr[0],arr[1],arr[2],arr[14],arr[15],best)),arr[0]["hit"],arr[0]["clockcv"])
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=b.SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack317_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
