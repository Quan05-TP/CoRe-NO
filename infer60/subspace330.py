"""H330. Protect the target contrast against an inaccurate error law.

Separate predictions that move the target from those that can explain
only exterior readings. Whiten the implied exterior covariance, SVD the
cross-covariance, and protect each scalar predictive covariance against
a possible signed mismatch. The risk claim is conditional, not pointwise.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import shield326 as h0
from .registry import ar,save,table
from .report69 import archive
u,s,p,m,t,b,e,a,D=h0.u,h0.s,h0.p,h0.m,h0.t,h0.b,h0.e,h0.a,h0.D
C=t.center
v=u.vector
STAGE="subspace330a"
JOBS=t.JOBS
SOURCE="f23ec5071b1fc5a100b2086984a15c9c8caad84b39599402a987e33b8517164d"
MODES=("Base","Rounded","Hindcast","Sine","Mixed","Consensus","Profile","Guarded",
       "Transport","Shield","Clean","Nuisance","Full","Unit","Inflated","Stable",
       "Adversarial","Flexible","Credible","AllSites","Near","Shrink","Diffuse","Uniform",
       "Structural","Smooth","Kernel","Mass","Difference","Coupled","Protect","Reject",
       "Risk","Shared","Late","Blend","Weak","Choice","Law","Auto")
FIELDS=("shape","raw","deep","first","held","ratio","gain","rawgain","move","reference",
        "size","modal","guarantee","separation","shared","clockgap","rank","risk","shift","noise","tail","prediction")
FOLDS=4


def apply(data,allow,law):
    scale,x,Q,dist,P,Y,mat,va,fn,osc,fa,fb=data[:12]
    n=len(scale)
    z=dist[388:421]
    ok=z>1.e-6
    good=z>=z[ok].quantile(.55)
    peak=z>=z[ok].quantile(.73)
    score=m.l.estimate(Q,P[...,0],z,allow)
    age=score.argmin(-1)
    packet=t.unroll(P,age)
    inc=packet[...,42:,:]-packet[...,9:42,:]
    y=t.unroll(Y,age)
    signal=Q[...,42:]-Q[...,9:42]
    direct=s.forecast(inc,mat)
    body=s.forecast(y,mat)
    sim=torch.cat([direct,body],-1)
    site=allow&good
    remote=allow&peak
    if int(remote.sum())<3:remote=site
    def ix(tag):return u.FIXED.index(tag)
    def get(tag):return sim[:,:,ix(tag)]
    def ext(g):return g[...,:33]
    def core(g):return g[...,33:]
    nominal=get("Bare")
    fixed=get("Decimal")
    stack=get("Stack")
    simple=get("Frequency")
    # All downstream alternatives share these complete solves.
    hist=.30*va+.30*fn+.20*fa+.20*fb
    r1=(signal-ext(nominal))
    # Calibrate an early reference on inner history sites. Low noise
    # solutions (rounded vs. fitted) can be unsuitable when extrapolated.
    df=.40*va+.35*fn+.25*fa
    hb=df[:,ix("Decimal")]
    hs=df[:,ix("Stack")]
    osc0=torch.sigmoid(13.*(osc-.56))
    choice=osc0[:,None,None]*fixed+(1.-osc0[:,None,None])*stack
    prior=torch.where((hb<1.16)[:,None,None],fixed,nominal)
    w1=(.85*stack+.15*simple)
    hint=torch.where((hs<1.12)[:,None,None],w1,nominal)
    base=torch.where((osc>.58)[:,None,None],prior,hint)
    # On a smooth law use amplitude-aware history evidence for the
    # degree of damping, without pooling anything across trajectories.
    W=torch.softmax(-20.*df,-1)
    uniform=(sim*W[:,None,:,None]).sum(2)
    deepErr=v(C(r1[...,remote]))/v(C(r1[...,site]))
    proxy=(deepErr*(site.sum()/remote.sum()).sqrt()).clamp(0.,1.)
    g=h0.choose(data[:12],allow,law)
    subset=torch.cat([g[0],g[1]],3)
    ref=lambda mode:subset[:,:,h0.MODES.index(mode)]
    late=ref("Worst")
    auto=ref("Automatic")
    masked=ref("Overlap")
    mixed=ref("NoScreen")
    d=ext(base)
    b0=core(base)
    # Nuisance scale is determined by early history plus geometry.
    # Unknown clock is selected separately, and treated as fixed in
    # the model-risk analysis. Include both raw and centered actions.
    H=torch.cat([inc,y],2)
    bank=H[...,1:]
    aplus=hist.clamp_min(.002)
    bh=aplus[:,ix("Bare")]
    pref=(aplus.amin(1)/bh.clamp_min(1.e-10)).clamp(0.,1.)
    prior0=torch.softmax(-11.*hist,-1).sqrt()
    # Representative scale for the projected solver bank. Do not let
    # degenerate zero perturbations or empty families set the ridge.
    xref=(x[:,1:]-x[:,:-1])[:,:,dist[:388]>=dist[:388].quantile(.68)]
    # Use only the allowed early exterior record for this regularizer.
    # If xref is nearly zero, retain a proper noise floor.
    sn=xref.square().mean((1,2)).sqrt().clamp_min(1.e-12)
    allowed=z[allow]
    radius=(allowed/allowed.max().clamp_min(1.e-9)).clamp(.01,1.)
    # Fixed scale derived from the final differences of the nominal
    # discrepancy, using history only. Prepared at run time in predict.
    scale0=data[12]
    early=(.9*scale0[:,None]+1.e-7).clamp_min(1.e-8)
    # A geometry-dependent noise multiplier downweights wall reflections.
    # The taper is estimated by contrasting distant early history shells.
    scale_profile=data[13]
    smooth=(1.-radius).pow(4)
    wt=1.+smooth[None,None]*scale_profile[:,None,None]
    new=torch.cat([ext(sim)[...,allow],core(sim)],3)
    ref0=torch.cat([ext(base)[...,allow],core(base)],2)
    A=(new-ref0[:,:,None]).transpose(2,3)
    block=bank[:,:,torch.cat([allow,torch.ones(y.size(2),device=Q.device,dtype=torch.bool)])]
    # Normalize all physical directions jointly in the exterior geometry,
    # then scale each by history discrepancy and a shared noise floor.
    r=signal[...,allow]-d[...,allow]
    L=int(allow.sum())
    I=torch.eye(L,device=Q.device,dtype=D)
    def compute(active,delta,noise):
        P=active[...,:L,:]
        B=active[...,L:,:]
        X=P/delta[...,None]
        Z=r/delta
        gram=X@X.mT+noise**2*I
        ch=torch.linalg.cholesky(gram)
        U=torch.linalg.solve_triangular(ch,X,upper=False)
        z=torch.linalg.solve_triangular(ch,Z[...,None],upper=False)
        # Cross-covariance in whitened coordinates. Keep physical units
        # for one modal uncertainty bound per prediction component.
        cross=B@U.mT
        left,svp,right=torch.linalg.svd(cross,full_matrices=False)
        span=(left.mT@B).square().sum(-1).sqrt().clamp_min(1.e-20)
        frac=svp/span
        assert frac.max()<1.00001
        def shrink(eps,inflate=1.):
            sv=(svp-eps*span).clamp_min(0.)/inflate
            value=(left@(sv[...,None]*(right@z))).squeeze(-1)
            return value,(sv.square().sum(-1)*inflate)
        exact,worth=shrink(0.)
        weak,_=shrink(.04,1.15)
        mid,bound=shrink(.12,1.5)
        high,_=shrink(.3,2.)
        conservative,_=shrink(.6,2.)
        m0=v(C(b0))
        total=B.square().sum((2,3)).clamp_min(1.e-32)
        norm=worth/total
        support=bound/total
        # Compute the center-silent measurement covariance directly via
        # an orthogonal projector onto the null of the center action.
        _,s0,vh=torch.linalg.svd(B,full_matrices=False)
        v0=vh*(s0>s0[...,:1]*1.e-8)[...,None]
        quiet=U-(U@v0.mT)@v0
        cf=quiet.square().sum((2,3))/U.square().sum((2,3)).clamp_min(1.e-30)
        band=(frac>.12).double().sum(-1)
        return [exact,weak,mid,high,conservative],(norm,support,cf,band,total.sqrt()/m0,bound)

    P0=block[...,:L,:]
    mag=(P0/wt[...,None]).square().mean(-2).sqrt()
    # Fixed smooth and solver directions are normalized separately per
    # case. Both classes are retained in the same uncertainty budget.
    norm=mag.clamp_min(early[...,None]*.25)
    structured=block*(early[...,None]/norm)[...,None,:]/(block.size(-1)**.5)
    std=early[...,None]*wt
    histbank=A*prior0[:,None,None,:]
    basis=torch.cat([histbank,structured*.45],3)
    action,cert=compute(basis,std,.8)
    raw,low,mid,high,strict=action
    c0,c1,cf,kappa,mass,lower=cert
    plain,_=compute(histbank,std,.7)
    smooth0,_=compute(structured[...,:30],std,.8)
    sparse,_=compute(structured[...,30:],std,.8)
    plain0,_=compute(basis,std*0.+early[...,None],.8)
    unif,_=compute(structured,std,.7)
    # Tapered weighted reference. Exclude agreement with a catastrophic
    # early mismatch from selecting an implausible solver unconditionally.
    def merit(g):
        d=(signal-ext(g))[...,remote]
        return (.62*v(C(d))/v(C(r1[...,remote]))+.38*v(d)/v(r1[...,remote]))
    # Coherent gain across independent history and query is a heuristic,
    # unlike the conditional excess risk for the linear maps alone.
    benefit=((.84-pref)*13.).sigmoid()[:,None]
    check=merit(late)
    test=merit(base)
    valid=(test<1.4)
    fallback=torch.where(valid[...,None],base,nominal)
    sensitive=(test>1.7)|(pref[:,None]<.55)
    risk=((test-check)*6.-1.).sigmoid()
    bridge=torch.where(sensitive[...,None],late,base)
    cmean=(simple*.35+stack*.65)
    rule=torch.where((osc>.58)[:,None,None],fixed,cmean)
    sel=(.10+.80*osc0)[:,None,None]*fixed+(.90-.80*osc0)[:,None,None]*stack
    blend=lambda z0,z1,p:z0+p[...,None]*(z1-z0)
    rare=.5*(late+masked)
    pose=torch.where(((test>1.6)|(pref[:,None]<.44))[...,None],rare,fallback)
    # Use the projected update on the stable branch. Crossing into
    # different propagation regimes is checked against direct controls.
    def adjust(ref,delta):
        return torch.cat([ext(ref),core(ref)+delta],2)
    def step(delta):
        return adjust(base,delta)
    protected=step(mid)
    filtered=torch.where(sensitive[...,None],rare,protected)
    update=torch.where(sensitive[...,None],late,step(low))
    primary=torch.where(((pref[:,None]<.50)|(test>1.5))[...,None],rare,protected)
    split=(osc>.58)[:,None,None]
    diffuse=torch.where(split,prior,stack)
    adaptive=torch.where(((pref[:,None]<.50)|(test>1.5))[...,None],rare,step(high))
    vals=[nominal,fixed,stack,simple,mixed,late,base,fallback,bridge,filtered,step(plain[2]),
          step(raw),step(low),step(mid),step(high),step(strict),adaptive,update,primary,
          step(plain0[2]),step(plain0[0]),step(plain[0]),diffuse,uniform,step(unif[2]),
          step(smooth0[2]),step(sparse[2]),step(unif[0]),step(smooth0[0]),step(sparse[0]),
          pose,torch.where((c1>.05)[...,None],protected,base),blend(fallback,late,risk),rare,auto,
          blend(fallback,rare,benefit),sel,choice,rule,masked]
    assert len(vals)==len(MODES)
    result=torch.stack(vals,2)
    gap=score.sort(-1).values
    # Convert the prospective absolute benefit back to physical units.
    noise=early.expand_as(c0)/sn[:,None]
    stats=(c0,c1,cf,proxy,gap[...,1]-gap[...,0],kappa,mass,pref[:,None].expand_as(c0),noise,test,lower*scale[:,None].square())
    return ext(result),core(result),age,stats


def prepare(h,q,k,mesh,state,rule,law,c,base,d,valid):
    data=s.prepare(h,q,k,mesh,c,state,rule,law,base,d,valid)
    scale,x,Q,dist,P,Y,mat,va,fn,osc,fa,fb=data
    co=c@mesh[0]["coeff"].T+state[:,3:4]*(c@mesh[0]["edge"].T)
    steps=torch.arange(2.,11.,device=c.device,dtype=D)
    H=p.forward(mesh[0],co,law,state[:,0],state[:,2],rule,steps,slice(388))/scale[:,None,None]
    f=(x-H).diff(dim=1)
    d=dist[:388]
    close=d>=d.quantile(.68)
    near=(d>1.e-6)&(d<d.quantile(.50))
    rms=lambda z:z.square().mean((1,2)).sqrt().clamp_min(1.e-9)
    noise=rms(f[:,:,close])
    flare=(rms(f[:,:,near])/noise).clamp(1.,300.)
    return (*data,noise,flare)


def predict(h,q,k,mesh,state,rule,law,c,base,d,valid,audit=False):
    data=prepare(h,q,k,mesh,state,rule,law,c,base,d,valid)
    scale,x,Q,dist=data[:4]
    z=dist[388:421]
    use=z>1.e-6
    good=z>=z[use].quantile(.55)
    peak=z>=z[use].quantile(.73)
    def trial(r,mask):
        return apply(r,mask,law)
    outer,core,age,stats=trial(data,use)
    if audit:
        for j in (0,1):
            other=Q.flip(1).clone()
            other[:,j]*=3.
            copy=(*data[:2],other,*data[3:])
            _,alt,clock,*_=trial(copy,use)
            torch.testing.assert_close(alt[:,1-j],core[:,j],atol=1.e-10,rtol=1.e-9)
            assert torch.equal(clock[:,1-j],age[:,j])
    # The decision is targeted to the center. A held exterior location
    # needs a different target operator. Only the reference prediction is
    # scored on held locations here, not its center-specific update.
    est,_,ca,_=trial(data,use&~peak)
    target=Q[:,:,None,42:]-Q[:,:,None,9:42]
    sh=v(C((est-target)[...,peak]))/v(C(target[...,peak]))
    raw=v((est-target)[...,peak])/v(target[...,peak])
    ratio=sh/sh[:,:,:1].clamp_min(1.e-20)
    rel=v(C(core-core[:,:,:1]))/v(C(core[:,:,:1]))
    ref=core[:,:,6:7]
    change=v(C(core-ref))/v(C(ref))
    norm=core.norm(dim=-1)
    vals=(sh,raw,sh,v(C((outer-target)[...,good]))/v(C(target[...,good])),sh,ratio,
          (ratio<1.-1.e-8).double(),(raw<raw[:,:,:1]*(1.-1.e-8)).double(),rel,change,norm,
          *[u[:,:,None]for u in stats])
    return core*scale[:,None,None,None],torch.stack([g.expand_as(sh)for g in vals],3),torch.stack([ca+13,age+13],2)


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    mesh=[ref]+[a.load(home,k,m,e.SOURCE)for m in ("partial","graph")]
    base,defects,valid=u.read(home,i%2)
    start=a.m.tick()
    state,choice=t.profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in t.RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for jx,ix in enumerate(sel.split(32)):
                val=predict(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix],base[ix],defects[ix],valid[ix],audit=jx==0)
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
        rows.append(dict(domain=k,version=version,mode=mode,exact=float((out["clock"][:,:,1]==np.array([13,14])).mean()),clockcv=float((out["clock"][:,:,0]==np.array([13,14])).mean()),closer=float((obj[:,5]<1.-1.e-8).mean()),movement=float((obj[:,8]>1.e-10).mean()),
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
            best=min(arr,key=lambda r:r["shape"])
            print(k,ver,best["mode"],*(round(arr[18][z],8)for z in ("deep","reference","modal","guarantee","separation","rank","risk","shift","noise","tail")),arr[18]["exact"])
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack330_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
