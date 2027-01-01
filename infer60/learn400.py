"""Development only. Learn support for the phase increment from removed measured apertures."""
from pathlib import Path
import sys,time,math,numpy as np
from . import acquire386 as a,array387 as v,value394 as c,kin388 as h,mode397 as o,real396 as m,gpu399 as g
from .registry import ar,table,save
ROOT="learn400b"
BASIS=("Center","Nearby","Proper","Phase","Fit","Soft","Cone")
def paths(d,tr,te):
    x=d.angle[te,None]-d.angle[tr]
    q=d.radius[te,None]*abs(np.cos(x/2.))*1.e3
    pitch=np.median(np.diff(d.angle))
    adj=np.arccos(np.cos(x)).min(1)/pitch
    # Absolute angular coverage of eligible opposite rays, normalized on a full circle.
    fan=np.exp(-.5*(q/5.)**2).sum(1)*pitch*d.radius.mean()*1.e3/(10.*math.sqrt(2.*math.pi))
    return np.stack([adj,q.min(1),fan])
def proposal(d,z,tr,te,bank):
    vals,r=g.metric(d,z,tr,te,bank)
    return np.stack([vals[name]for name in BASIS]),paths(d,tr,te),r
def folds(d,z,tr,kind,bank):
    pairs=[]
    # Group by contiguous angle or decimation. Each of the held receivers is removed before fitting.
    for j in range(4):
        rank=np.arange(len(tr))
        if kind=="gap":keep=(rank*4//len(tr)!=j)
        else:keep=rank%4!=j
        val=~keep
        x,features,_=proposal(d,z[:,keep],tr[keep],tr[val],bank)
        pairs.append([x,z[:,val],features])
    return tuple(np.concatenate(q,axis=k)for k,q in zip((2,1,1),zip(*pairs)))
def weights(hist,feat):
    W,Y,features=hist
    K,L,N,F=W.shape
    # Compare aggregate and transferable incremental value, on the same spectra and folds.
    band=np.digitize(v.F/1.e6,[.50,.75,1.,1.4,2.,2.8,4.,5.8])
    diag,blind,fan=feat
    ds,b0,s0=features
    sim=np.exp(-.5*((s0-fan[:,None])/.20)**2-.5*(np.log((ds+1.)/(diag[:,None]+1.))/1.3)**2)
    sim*=np.exp(-.5*((b0-blind[:,None])/6.)**2)
    conf=np.clip((fan-.035)/.35,0.,1.)*np.clip((12.-blind)/6.,0.,1.)
    prior=np.zeros((len(diag),K))
    prior[:,0]=.23*(1.-conf)
    prior[:,1]=.77*(1.-conf)
    prior[:,4]=.23*conf;prior[:,5]=.19*conf;prior[:,6]=.58*conf
    stack=[]
    for q in range(band.max()+1):
        fl=band==q
        P=W[...,fl];T=Y[...,fl]
        scale=(np.mean(abs(T)**2,(1,2),keepdims=True)+1.e-28)**-.5
        A=P*scale
        B=T*scale
        G=np.einsum("ilnf,jlnf->nij",A.conj(),A).real/(L*fl.sum())
        p=np.einsum("ilnf,lnf->ni",A.conj(),B).real/(L*fl.sum())
        g0=G.mean(0);h0=p.mean(0)
        risk=np.diag(g0)-2*h0
        def w(x):return np.broadcast_to(x,(len(diag),K))
        cv=np.eye(K)[risk.argmin()]
        mix=np.exp(-(risk-risk.min())/.035);mix/=mix.sum()
        ridge=np.linalg.solve(g0+.010*np.eye(K),h0)
        g=np.einsum("tn,nij->tij",sim,G)
        h=sim@p
        def fit(ridge):
            mat=g+ridge[:,None,None]*np.eye(K)
            return np.linalg.solve(mat,(h+ridge[:,None]*prior)[...,None])[...,0]
        adapt=fit(1.+.025*sim.sum(1))
        # Test each conditional wave increment against the local/no-reflection path.
        target=np.array([0.,0.,0.,0.,.32,.23,.45])
        null=np.eye(K)[2]
        step=target-null
        num=(h-g@null)@step
        den=(g@step)@step
        q0=(num+.42)/(.42+np.maximum(den,0.))
        vv=np.clip(q0,0.,1.25)
        update=null+vv[:,None]*step
        weak=np.array([.26,.74,0.,0.,0.,0.,0.])
        inc=conf[:,None]*update+(1.-conf[:,None])*weak
        stack.append(np.stack([w(cv),w(mix),w(ridge),adapt,inc]))
    return np.stack(stack),band

def combine(W,feat,hist):
    beta,band=weights(hist,feat)
    res={}
    for j,key in enumerate(("CV","Blend","Stack","Adapt","Increment")):
        res[key]=np.einsum("fnk,klnf->lnf",beta[band,j],W)
    return res
def assemble(d,z,kind,bank,detail=False):
    tr,te=a.mask(d.n,kind)
    clk=time.monotonic
    t=clk()
    W,feat,r=proposal(d,z,tr,te,bank)
    timing=dict(bank=clk()-t)
    pos,blind,fan=feat
    t=clk()
    local,cover,corr=o.load_neighbors(d,z,kind,bank)
    timing["neighbor"]=clk()-t
    t=clk()
    hist=folds(d,z,tr,kind,bank)
    timing["folds"]=clk()-t
    t=clk()
    cv=combine(W,feat,hist)
    timing["decide"]=clk()-t
    center,near,proper,phase,fit,soft,cone=W
    supported=np.clip((fan-.035)/.32,0.,1.)*np.clip((12.-blind)/6.,0.,1.)
    # Inspect the uncovered cone separately. Interpolation across a small missing
    # angular step and continuation across a large hole share no visibility guarantee.
    stage=local["TwoStage"];simple=local["Simple"]
    confidence=np.clip((corr-.44)/.31,0.,1.)
    screen=confidence*local["Aligned"]+(1.-confidence)*stage
    t=clk()
    _,phi=c.shifted(d,z,tr)
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    taper=np.clip((326.-abs(np.arange(v.Q)-mid))/88.,0.,1.)
    def gate(outer,inner):
        T=lambda x:v.invert(x*phi[te],False)
        return np.fft.rfft((1.-taper)*T(outer)+taper*T(inner),axis=-1)[...,v.USED]/phi[te]
    # Deep shadow carries the smooth waveform for the shell, with very little interior evidence.
    unobserved=gate(.18*center+.82*near,.88*center+.12*near)
    weak=gate(near,.80*center)
    focus=gate(.58*fit+.25*soft+.17*cone,.82*cone+.18*soft)
    base=supported[:,None]*focus+(1.-supported[:,None])*unobserved
    contrast=supported[:,None]*cv["Increment"]+(1.-supported[:,None])*unobserved
    joint=gate(.65*base+.20*contrast+.15*cv["Blend"],
               .76*base+.24*cv["Blend"])
    under=np.clip((.67-corr)/.4,0.,1.)
    # The shell can have low temporal bandwidth despite poor coherence across sites.
    refine=gate((1.-.55*under)*screen+.55*under*near,
                (1.-.40*under)*screen+.40*under*center)
    dense=screen if kind=="sparse"else refine
    use=lambda near,p:np.where(cover[:,None],near,p)
    res={**cv,**dict(zip(BASIS,W)),**local}
    for name,p in cv.items():res["Patch"+name]=use(dense,p)
    res["Design"]=use(dense,joint)
    res["Aperture"]=use(dense,base)
    res["Exchange"]=use(dense,focus)
    res["NoAngle"]=use(dense,phase)
    res["NoOpposite"]=use(dense,proper)
    res["Shadow"]=use(dense,weak)
    res["Fixed"]=use(simple,joint)
    res["AllViews"]=np.where(cover[:,None],.8*dense+.2*cv["Blend"],joint)
    res["Grow"]=np.where(cover[:,None],refine,joint)
    timing["route"]=clk()-t
    return res,dict(corr=float(corr),**timing,**r),feat
def run(root,home,i):
    t=time.monotonic()
    rows=[]
    for j in range(2):
        d=v.measured(home,j);bank=h.geom(d)
        for k in range(i,12,4):
            obj=a.DEV[k//2];kind=a.MASKS[k%2]
            tr,te=a.mask(d.n,kind)
            z=v.preprocess(d.observed(obj,kind))
            start=time.monotonic()
            pred,stat,feat=assemble(d,z,kind,bank)
            dur=time.monotonic()-start
            gt=v.preprocess(d.development(obj))[:,te]
            scores=v.metrics(d,z,gt,pred,tr,te,v.cart(d,48))
            for name,sc in scores.items():
                rows.append(dict(device=j,layout=kind,subject=obj,method=name,seconds=dur,**stat,**dict(zip(v.KEYS,sc.mean(0)))))
            print(j,obj,kind,round(dur,2),round(time.monotonic()-t,2),flush=True)
        ar.put(root/f"r{i+4*j}.json",dict(rows=[r for r in rows if r["device"]==j]))
    print("end",i,flush=True)
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":h.report(root,home,"pack400_")
    else:run(root,home,int(job))
