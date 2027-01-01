"""H278. Identify speed, elapsed time and hidden change separately.

New synthetic controls. The unknown-law readout only sees h and one
query. Metadata and known-parameter reconstructions are diagnostic.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import phase260 as p,simulate246 as sim
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr,rms
D=torch.double
STAGE="lab278a"
PANELS=("Rest","Velocity","Noisy","Wide","Mass","MassFree","Plate","PlateFree")
SIZE=32
SEED=2783415
NAMES=(*p.NAMES,"KnownDispersion","KnownClock","KnownBoth")
FIELDS=("rate","age","penalty","margin","mass","truth_rate","truth_age","residual","clock_estimate","cutoff")


def generate(i,j):
    dev="cuda"
    g=torch.Generator(device=dev).manual_seed(SEED+i*4733+j*24077)
    n=SIZE
    def random():return torch.rand(n,1,1,generator=g,device=dev,dtype=D)
    def noise(*s):return torch.randn(n,*s,generator=g,device=dev,dtype=D)
    _,_,rr,_,_=sim.grid(dev)
    k=(4,6,6,10,6,6,6,6)[j]
    free=j in (1,3,5,7)
    sd=(0.,0.,.015,.005,.002,.002,.002,.002)[j]
    # Coefficients of the exact real solution cos(wt) A + sin(wt) B.
    mask=(rr>0)&(rr<=(2.*np.pi/64*k)**2+1.e-12)
    a,b=[torch.fft.fft2(noise(64,64))*mask for _ in range(2)]
    if not free:b=b*0.
    rate=.35+2.35*random()
    mu=.16+.44*random()if j in (4,5)else 0.*rate
    power=2 if j>=6 else 1
    w=(rate.square()*rr.pow(power)+mu.square()).sqrt()
    t=torch.arange(19,dtype=D,device=dev)
    phase=w[:,None]*t[None,:,None,None]
    field=torch.fft.ifft2(a[:,None]*phase.cos()+b[:,None]*phase.sin()).real
    field=field/field.square().mean((1,2,3),True).sqrt()
    time=torch.rand(n,6,device=dev,generator=g).argsort(1)[:,:2]+13
    obs=field+sd*noise(19,64,64)
    h,q,_=sim.gather(obs.float(),time)
    y=sim.gather(field.float(),time)[2]
    return h,q,ctr(y),rate.flatten(),mu.flatten(),time,k,free,power


def known(h,q,rate,mass,age,cutoff,free,power):
    # Known basis truncation, frequency relation and initial velocity class.
    # Only diagnostics have access to parameters. No true field amplitude.
    geo=p.setup(h.device,64,cutoff,.001,free)
    ids,lo,hi,X,B,C,freq,costs,t,future,clock,speeds,left=geo
    true=(rate[:,None].square()*freq.pow(power*2)+mass[:,None].square()).sqrt()
    hist=ctr(h[:,ids].double())
    def basis(U,t):
        a=true[:,None]*t[...,None]
        return torch.cat((U,U),1)*torch.cat((a.cos(),a.sin()),-1)if free else U*a.cos()
    def profile(w):
        a=t[:,None]*w[:,None]
        Z=torch.cat([a.cos(),a.sin()],2)if free else a.cos()
        U=torch.cat([X,X],1)if free else X
        weight=.00003*torch.eye(U.size(1),device=h.device,dtype=D)
        G=(U.T@U)*(Z.mT@Z)+weight
        L=torch.linalg.cholesky(G)
        return torch.cholesky_solve(((hist@U)*Z).sum(1)[:,:,None],L)
    a=profile(true)
    obs=(basis(B.repeat(len(future),1),(future[:,None]+clock[None]).reshape(-1))@a).reshape(len(h),len(future),-1)
    q=q.double()
    delta=q[...,hi]-q[...,lo]
    r1=ctr(q[:,:,None,lo]-obs[:,None,:,lo])
    r2=ctr(delta[:,:,None]-(obs[:,None,:,hi]-obs[:,None,:,lo]))
    score=rms(r1)/p.w.fault(q[...,lo])[...,None]+.65*rms(r2)/p.w.fault(delta)[...,None]
    est=future[score.argmin(2)].long()
    # Estimate the clock with the true law. Contrast with an estimated
    # dispersion under the true clock and the H260 unconstrained fit.
    def delta_y(tm):
        s=tm.flatten(1).repeat_interleave(16,1)
        return ctr(((basis(C.repeat(2,1),s)-basis(C.repeat(2,1),s-1))@a).reshape(len(h),2,16))
    pred1=delta_y(est)
    pred2=delta_y(age)
    scale=rms(hist.flatten(1))
    rate0,x,_,_=p.identify(hist/scale[:,None,None],geo,free)
    true=rate0[:,None]*freq
    a=x[:,:,None]*scale[:,None,None]
    return torch.stack([pred1,delta_y(age),pred2],2),est


def twins():
    # Exact finite domain of dependence of a local discrete wave.
    # Two opposite compact initial displacements with identical zero
    # history at every measured site. Their centered responses differ.
    c=torch.linspace(.20,.63,32,device="cuda",dtype=D)[:,None,None]
    u=torch.zeros(32,64,64,device="cuda",dtype=D)
    u[:,32,32]=1.
    hist=[u]
    def lap(a):return sum(a.roll(d,j)for d in (-1,1)for j in (1,2))-4.*a
    hist.append(u+.5*c.square()*lap(u))
    for j in range(2,15):
        hist.append(2.*hist[-1]-hist[-2]+c.square()*lap(hist[-1]))
    v=torch.stack(hist,1)
    age=torch.tensor([13,14],device="cuda").expand(len(u),2)
    h,q,y=sim.gather(v,age)
    assert int(torch.count_nonzero(h))==int(torch.count_nonzero(q))==0
    mag=ctr(y).norm(dim=-1)
    assert mag.min()>0.
    return [dict(speed=float(w),age=t,observation_gap=0.,response_gap=float(2.*z),minimax=float(z))
       for w,a in zip(c.flatten(),mag)for t,z in zip((13,14),a)]


def file(root,i,j):return root/f"{PANELS[j]}_{i}.npz"


@torch.no_grad()
def run(root,home,i):
    tick=lambda:sim.p.b.clock("cuda")
    sim.p.b.timecheck()
    if i==0 and not(root/"twins.csv").exists():table(root/"twins.csv",twins())
    for j,name in enumerate(PANELS):
        fn=file(root,i,j)
        tag=fn.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(fn)==ar.get(tag)["sha"]
            continue
        h,q,y,rate,mu,age,k,free,power=generate(i,j)
        t=tick()
        v,info=p.solve(h,q)
        elapsed=tick()-t
        z,cl=known(h,q,rate,mu,age,k,free,power)
        pred=torch.cat([v,z],2)
        err=(pred-y[:,:,None]).norm(dim=3)
        met=torch.stack([info[...,0],info[...,1],info[...,7],info[...,14],mu[:,None].expand_as(age),
             rate[:,None].expand_as(age),age,info[...,2],cl,info[...,18]],2)
        assert pred.isfinite().all()and met.isfinite().all()
        arr=dict(h=h,q=q,y=y,measure=met,error=err,base=y.norm(dim=2))
        sha=save(fn,**{k:v.cpu().numpy()for k,v in arr.items()})
        ar.put(tag,dict(sha=sha,panel=name,seed=i,time=elapsed))
        print("done",name,i,round(elapsed,2),flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={}
    rows=[]
    for j,k in enumerate(PANELS):
        values=[]
        for i in SLOTS:
            fn=file(root,i,j)
            tag=ar.get(fn.with_suffix(".json"))
            assert (tag["panel"],tag["seed"])==(k,i)
            values.append(ar.load(fn,tag["sha"]))
            files[fn.name]=tag
        val={s:np.concatenate([v[s]for v in values])for s in ("measure","error","base")}
        a=val["measure"]
        r=np.abs(a[...,0]/a[...,5]-1.)
        t=np.abs(a[...,1]-a[...,6])
        for m,x in enumerate(NAMES):
            e=val["error"][:,:,m]
            rows.append(dict(panel=k,method=x,trajectories=len(a),ratio=float(e.sum()/val["base"].sum()),
                speed_med=np.median(r),speed10=(r<.1).mean(),age=(t<.5).mean(),age_mae=t.mean(),
                age_with_law=(a[...,8]==a[...,6]).mean(),gain=(e<val["base"]).mean()))
    table(root/"metrics.csv",rows)
    ar.put(root/"sealed.json",dict(files=files,fields=FIELDS,methods=NAMES,seed=SEED,
            metrics=ar.stamp(root/"metrics.csv"),twins=ar.stamp(root/"twins.csv")))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["metrics.csv","twins.csv","sealed.json"],"pack278_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
