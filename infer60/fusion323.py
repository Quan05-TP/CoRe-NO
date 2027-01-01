"""H323. Conditional response in an empirically identified subspace.

Model source, clock, generator and relative step via H304/H307. Model
remaining discrepancy with a shared bank of projected response functions,
competing against fixed, Bayesian and empirical risk alternatives that
access every one of the same solves. Interleave held-out exterior sites.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import resolve322 as r
from .registry import ar,table,save
from .report69 import archive
m=r.t
t,b,p,e,a,D=m.t,m.b,m.p,m.e,m.a,m.D
STAGE="fusion323a"
SOURCE="7f646f6e0d7a6b07866b4023b54d84473537417817874d35537b03674c0b94e4"
JOBS=m.JOBS
FOLDS=4

PHYS=("Bare","Decimal","Frequency","Reaction","Model","Derivative","FitTime","Transfer","Full","Sparse",
      "WaveFit","HeatFit","LawPrior","SolverChoice","Stack","Selected")
CORES=tuple(f"{kind}_{value}"for kind in ("cg","diag","bicg","fixed")for value in (r.FIXED if kind=="fixed"else r.TOLS))
RIDGE=("Smooth","All","Krylov","Whiten","Mild","Strong","Weak","Global","DerivativeOnly","Level","Damped","History","Empirical")
FIXED=PHYS+CORES+RIDGE
SELECTION=("Forecast","Hindcast","Packet","Joint","Soft","Marginal","Balance","Consensus","Switch","Gate","Shrink")
MODES=FIXED+SELECTION
FIELDS=("shape","raw","level","relative","move","ratio","win","change","angle","check","stability")
C=t.center


def read(home,j):
    z=home/r.STAGE
    assert ar.stamp(z/"sealed.json")==SOURCE
    parts=ar.get(z/"sealed.json")["files"]
    defects=[]
    for x in range(j,8,2):
        doc=ar.load(z/f"{x}.npz",parts[str(x)])
        if x==j:
            base=doc["base"];usable=doc["usable"]
        else:
            assert np.max(np.abs(base-doc["base"]))<1.e-10 and np.array_equal(usable,doc["usable"])
        defects.append(torch.as_tensor(doc["defect"],device="cuda"))
    return (torch.as_tensor(base,device="cuda"),torch.cat(defects,1).permute(0,2,3,1),torch.as_tensor(usable,device="cuda"))


def vector(v):
    return v.norm(dim=-1).clamp_min(1.e-18)


def pick(v,j):
    return v[torch.arange(len(v),device=v.device),j]


def train(h,fields,dist,law):
    H=fields[:,:9,:388]
    x=h-H[...,0]
    T=H[...,1:]
    n=x.shape[0]
    ii=torch.arange(388,device=x.device)
    mask=dist>=dist.quantile(.68)
    val=mask&(ii%4==2)
    keep=mask&~val
    med=x[:,:,keep].abs().flatten(1).median(1).values.clamp_min(1.e-10)
    pres=(1.+(x/(med[:,None,None]*5.)).square()).rsqrt()
    activity=pres*(keep.double()+.08*(~mask&(dist>1.e-6)&(ii%4!=2)))
    r0=T.shape[-1]
    D0=len(m.NAMES)
    assert r0==D0+1+len(CORES)
    W,report,_,_=m.residuals(h,H[...,:D0+1],dist)
    get=lambda name:torch.nn.functional.pad(W[:,m.FIT.index(name)],(0,r0-D0))
    sol=torch.eye(r0,device=x.device,dtype=D)[D0:][None].expand(n,-1,-1)
    sol=torch.cat([sol[:,:1],sol[:,1:]+sol[:,:1]],1)
    wt=lambda name:sol[:,1+CORES.index(name)]
    # Compare fixed solver levels and law-conditional decisions for both
    # dynamics. These two are input-informed exterior preferences.
    wf=wt("fixed_11")
    hf=wt("bicg_2e-06")
    ch=wf if law else hf
    rule=get("Derivative" if law else "Frequency")
    def forecasts(params,sl,sites):
        U=T[:,sl,sites].diff(dim=1).flatten(1,2)
        Y=x[:,sl,sites].diff(dim=1).flatten(1)
        return vector(params@U.mT-Y[:,None])/vector(Y)[:,None]
    sh=forecasts(sol,slice(0,7),keep)
    z=forecasts(sol,slice(5,None),val)
    hist=.5*sh+.5*z
    choose=pick(sol,hist.argmin(1))
    soft=torch.softmax(-20.*hist,-1)
    mix=(soft[:,None]@sol)[:,0]
    # Weak and strong damping share the same normalized normal matrix.
    out=[get("Anchor"),sol[:,0],get("Frequency"),get("Reaction"),get("Isotropic"),get("Derivative"),
         get("Unregularized"),get("Tangent"),get("Full"),get("Low"),wf,hf,rule,ch,mix,choose]
    fixed=torch.cat([torch.stack(out,1),sol[:,1:]],1)
    row=torch.arange(r0,device=x.device)
    ridge=[]
    for mode in RIDGE:
        w=activity
        use=row>=0
        if mode=="Global":w=(dist>1.e-6)[None,None]*(ii%4!=2);w=w.expand_as(x).double()
        if mode=="Smooth":use=row<D0
        if mode=="Krylov":use=row>=D0
        if mode=="Mild":use=(row<7)|(row>=D0)
        if mode=="History":w=pres*keep
        scalar=3. if mode!="Level"else 0.
        if mode=="DerivativeOnly":scalar=200.
        A=T*use
        wx=w*x
        e1=x.diff(dim=1)*w[:,1:]*scalar
        v=torch.cat([wx.flatten(1),e1.flatten(1)],1)
        mat=torch.cat([(A*w[...,None]).flatten(1,2),
             (A.diff(dim=1)*w[:,1:,:,None]*scalar).flatten(1,2)],1)
        norm=mat.norm(dim=1).clamp_min(1.e-22)
        energy=v.norm(dim=1,keepdim=True).clamp_min(1.e-14)
        power=1. if mode=="Whiten" else .5
        s=norm.clamp_min(energy*.001)**power
        U=mat/s[:,None]
        lam={"Strong":.4,"Weak":.0004,"Empirical":.15}.get(mode,.025)*energy[:,0]**(2.-2.*power)
        beta,S=t.head(U,v,lam)
        if mode=="Damped":beta=m.l.shrink(beta,S)
        delta=beta/s
        if mode=="Empirical":
            g=forecasts(delta[:,None],slice(5,None),val)[:,0]
            delta=delta*(1.-g.square()).clamp(0.,1.)[:,None]
        ridge.append(delta)
    mat=torch.cat([fixed,torch.stack(ridge,1)],1)
    # Reserve 1/4 of the interior-facing history sensors for an auxiliary
    # check. None of these observations enter the final late-site score.
    hind=forecasts(mat,slice(0,7),val)
    future=forecasts(mat,slice(5,None),val)
    assert mat.shape[1]==len(FIXED)
    return mat,hind,future


def selector(u,x,offset,va,fn,mask):
    y=u[...,mask]
    dx=C(offset[...,mask])
    r0=C(y-dx[:,:,0])
    V=dx-dx[:,:,:1]
    err=r0[:,:,None]-V
    score=vector(err)/vector(r0)[:,:,None]
    pool=V.shape[-2]
    eye=torch.eye(pool,device=x.device,dtype=D)
    va=va[:,None].expand_as(score)
    fn=fn[:,None].expand_as(score)
    train=.35*va+.65*fn
    obj=.7*score+.3*train
    s=torch.softmax(-20.*obj,-1)
    Vn=V/vector(r0)[:,:,None,None]
    r=r0/vector(r0)[:,:,None]
    # Gaussian pseudo-evidence with a geometric penalty for a large
    # response move and an independent historical validation score.
    mag=vector(Vn)
    gain=(Vn*r[:,:,None]).sum(-1)
    alpha=(gain/mag.square().clamp_min(1.e-24)).clamp(0.,1.)
    adj=(2.*alpha*gain-alpha.square()*mag.square())
    agree=((1.-train.square()).clamp(-1.,1.)+.25)
    soft=torch.softmax((adj-.04*alpha*mag+.30*agree)*14.,-1)
    def combine(a):
        return (a*alpha)+(1.-(a*alpha).sum(-1,True))*eye[0]
    winner=lambda v:eye[v.argmin(-1)]
    group=[FIXED.index(z)for z in ("Bare","LawPrior","SolverChoice","Stack","Krylov","Derivative","Full","Frequency","FitTime","Decimal")]
    g=eye[group]
    lock=FIXED.index("SolverChoice")
    fb=FIXED.index("LawPrior")
    pr=(score[...,lock]<score[...,fb])&(train[...,lock]<1.2)
    accept=(score[...,lock]<.95)&(train[...,lock]<1.05)
    cap=(gain[...,fb]/mag[...,fb].square().clamp_min(1.e-24)).clamp(0.,1.)[...,None]
    return torch.stack([winner(fn),winner(train),winner(score),winner(obj),s,combine(soft),
              torch.softmax(-25.*obj[...,group],-1)@g,
              combine(torch.softmax(10.*(adj*agree-2.*(train-1.).clamp_min(0.)),-1)),
              torch.where(pr[...,None],eye[lock],eye[fb]),
              torch.where(accept[...,None],eye[lock],eye[0]),
              cap*eye[fb]+(1.-cap)*eye[0]],2)


def predict(h,q,k,mesh,state,rule,law,c,base,d,valid):
    u=mesh[0]
    scale=h[:,36:].square().mean(1).sqrt().clamp_min(1.e-14)
    nominal=m.spectral(mesh,c,state,rule,law)
    raw=nominal[...,0]
    shift=(base-raw)*valid[:,None,None]
    F=torch.cat([nominal,shift[...,None],d.double()*valid[:,None,None,None]],3)/scale[:,None,None,None]
    x=h[:,36:].reshape(-1,10,388)[:,1:]/scale[:,None,None]
    q=q/scale[:,None,None]
    dist=p.wall(k,u["xy"])
    H,P,Y=t.sample(F)
    W,va,fn=train(x,F,dist[:388],law)
    z=dist[388:421]
    good=z>=z[z>1.e-6].quantile(.55)
    rank=z.argsort(descending=True).argsort()
    obs=q[...,42:]-q[...,9:42]
    saved=q.new_zeros(len(x),2,len(MODES),33)
    lev=saved.clone()
    clocks=[]
    for fold in range(FOLDS+1):
        allow=rank%FOLDS!=fold
        age=m.l.estimate(q,P[...,0],z,allow).argmin(2)
        clocks.append(age+13)
        vals=t.unroll(P,age)
        v=vals[...,42:,:]-vals[...,9:42,:]
        ext=v[:,:,None,:,0]+W[:,None]@v[...,1:].mT
        M=selector(obs,x,ext,va,fn,good&allow)
        f=torch.cat([W[:,None].expand(-1,2,-1,-1),M@W[:,None]],2)
        if fold<FOLDS:
            saved[...,~allow]=(v[:,:,None,:,0]+f@v[...,1:].mT)[...,~allow]
            lev[...,~allow]=(vals[:,:,None,42:,0]+f@vals[...,42:,1:].mT)[...,~allow]
        else:
            jj=t.unroll(Y,age)
            pr=jj[:,:,None,:,0]+f@jj[...,1:].mT
            weights=M
    obs=obs[:,:,None,good]
    est=saved[...,good]
    change=C(est-est[:,:,:1])
    initial=C(obs-est[:,:,:1])
    corr=(initial*change).sum(-1)/vector(initial)/vector(change)
    ratio=vector(C(est-obs))/vector(initial)
    delta=vector(C(pr-pr[:,:,:1]))/vector(C(pr[:,:,:1]))
    y0=q[:,:,None,42:][...,good]
    age=torch.stack(clocks,2)
    stability=(age[:,:,:4]!=age[:,:,4:]).double().mean(2,True)
    check=torch.cat([fn[:,None].expand(-1,2,-1),(weights@fn[:,None,:,None]).squeeze(-1)],2)
    losses=(vector(C(est-obs))/vector(C(obs)),vector(est-obs)/vector(obs),vector(lev[...,good]-y0)/vector(y0),
           ratio,vector(change)/vector(C(obs)),delta,(ratio<1.).double(),(delta>1.e-10).double(),corr,check,stability.expand_as(ratio))
    return pr*scale[:,None,None,None],torch.stack(losses,3),age,weights


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    mesh=[ref]+[a.load(home,k,m,e.SOURCE)for m in ("partial","graph")]
    base,defects,valid=read(home,i%2)
    start=a.m.tick()
    state,choice=t.profile(aux,version)
    values=[];indices=[]
    for law in (0,1):
        for rule in t.RULES:
            sel=torch.where((state[:,1]==law)&(choice//4==p.RULES.index(rule)))[0]
            if not len(sel):continue
            for ix in sel.split(32):
                val=predict(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix],base[ix],defects[ix],valid[ix])
                assert all(v.isfinite().all()for v in val)
                values.append(val)
                indices.append(ix)
            print(i,law,rule,len(sel),round(a.m.tick()-start,2),flush=True)
    seq=torch.cat(indices)
    assert len(seq)==len(seq.unique())==len(h)
    order=seq.argsort()
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("pred","metrics","clock","weights"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for j,mode in enumerate(MODES):
        obj=out["metrics"][:,:,j].reshape(-1,len(FIELDS))
        rows.append(dict(domain=k,version=version,mode=mode,hit=float((out["clock"][:,:,4]==np.array([13,14])).mean()),clockcv=float((out["clock"][:,:,:4]==np.array([13,14])[None,:,None]).mean()),closer=float((obj[:,3]<1.).mean()),movement=float((obj[:,5]>1.e-10).mean()),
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
            print(k,ver,best["mode"],*(round(x["shape"],9)for x in (arr[0],arr[12],arr[13],arr[49],arr[-5],best)),arr[0]["hit"],arr[0]["clockcv"])
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack323_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
