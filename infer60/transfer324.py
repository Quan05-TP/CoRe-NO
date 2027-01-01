"""H324. Transfer of solver errors under spatially disjoint evaluation.

No new physics evaluations. Learn a conditional transfer rule from
the changes at exterior sites. Remove weak spatiotemporal directions
with respect to solution differences, without screening on interior
truth. All procedures receive identical exterior data and predictions.
"""
from pathlib import Path
import sys,numpy as np,torch
from . import fusion323 as u
from .registry import ar,table,save
from .report69 import archive
p,m,t,b,e,a,D=u.p,u.m,u.t,u.b,u.e,u.a,u.D
C=t.center
v=u.vector
STAGE="transfer324a"
SOURCE="f521efbe21c7ae7fd998008f313a727d3ae4201ea7755249b0facb2474dbb910"
JOBS=u.JOBS
FOLDS=4
CHOICE=("Bare","Decimal","Derivative","Frequency","Model","SolverChoice","Stack","Selected","Whiten","All",
        "Strong","Soft","Marginal","Consensus","Switch","Gate","LawPrior")
SUPPORT=("Conditional","State","LateOnly","EarlyOnly","Reuse","Kernel","Simple","Relevant",
         "Shallow","Deep","Least","Ensemble","Quantile","Angle","Project","Shrunk","Null","Safe","Band",
         "Nominal","Wave","Diffuse")
MODES=CHOICE+SUPPORT
FIELDS=("shape","raw","near","far","deep","all","ratio","hit","speed","gain","amplitude","smooth","energy")


def forecast(T,weights):
    return T[:,:,None,:,0]+weights[:,None]@T[...,1:].mT


def prepare(h,q,k,mesh,c,st,rule,law,base,d,valid):
    r=mesh[0]
    scale=h[:,36:].square().mean(1).sqrt().clamp_min(1.e-14)
    raw=m.spectral(mesh,c,st,rule,law)
    F=torch.cat([raw,(base-raw[...,0])[...,None]*valid[:,None,None,None],d.double()*valid[:,None,None,None]],3)/scale[:,None,None,None]
    H,P,Y=t.sample(F)
    x=h[:,36:].reshape(-1,10,388)[:,1:]/scale[:,None,None]
    q=q/scale[:,None,None]
    dist=p.wall(k,r["xy"])
    mat,va,fn=u.train(x,F,dist[:388],law)
    d0=dist[:388]
    keep=d0>=d0.quantile(.68)
    mirror=d0>=d0.quantile(.84)
    y=x-H[...,0]
    defect=H[...,1:]
    residual=y[:,:,keep].diff(dim=1)
    # Temporal oscillation of the discrepancy, independent of solution scale.
    level=lambda z:z.flatten(1).norm(dim=1).clamp_min(1.e-17)
    osc=level(residual.diff(dim=1))/level(residual)
    # Construct history-only cross-forecast penalties from the innermost
    # retained locations. The nominal fit already saw some of this history.
    def context(mask):
        X=defect[:,5:,mask].diff(dim=1).flatten(1,2)
        R=y[:,5:,mask].diff(dim=1).flatten(1)
        total=mat@X.mT
        return v(total-R[:,None])/v(R)[:,None]
    a0=context(mirror)
    a1=context(keep&~mirror)
    return scale,x,q,dist,P,Y,mat,va,fn,osc,a0,a1


def weights(data,allow):
    scale,x,q,dist,P,Y,mat,va,fn,osc,fa,fb=data
    n=len(scale)
    z=dist[388:421]
    good=z>=z[z>1.e-6].quantile(.55)
    peak=z>=z[z>1.e-6].quantile(.73)
    hit=good&allow
    age=m.l.estimate(q,P[...,0],z,allow).argmin(2)
    packet=t.unroll(P,age)
    inc=packet[...,42:,:]-packet[...,9:42,:]
    ext=forecast(inc,mat)
    obs=q[...,42:]-q[...,9:42]
    extra=u.selector(obs,x,ext,va,fn,hit)
    I=torch.eye(len(u.FIXED),device=x.device,dtype=D)[None,None].expand(n,2,-1,-1)
    actions=torch.cat([I,extra],2)
    ix=[u.MODES.index(name) for name in CHOICE]
    short=actions[:,:,ix]
    bank=short@ext
    # The two most effective history and query-only correction branches
    # are evaluated in the same computational graph. Combine their weight
    # vectors in the *observable* space before projecting to the target.
    def name(j):return short[:,:,CHOICE.index(j)]
    nominal=name("Bare")
    X=name("Marginal");S=name("Stack")
    damp=torch.sigmoid(10.*(osc-.62))[:,None,None]
    split=(osc>.55)[:,None,None]
    slow=(1.-damp)
    predict=damp*X+slow*S
    risk=.2*fa+.2*fb+.2*va+.4*fn
    ste=(short@risk[:,None,:,None]).squeeze(-1)
    def compute(mask):
        gr=C(obs[...,mask])
        y=C(bank[...,mask])
        obj=gr-y[:,:,0]
        step=y-y[:,:,:1]
        norm=v(obj)[:,:,None]
        gain=(step*obj[:,:,None]).sum(-1)/norm.square()
        delta=(v(step)/norm).square()
        return gain,delta,v(gr[:,:,None]-y)/norm
    gain,mag,riskQ=compute(hit)
    sm,_,rz=compute(allow&peak)
    small=hit&~peak
    _,_,rs=compute(small)
    alpha=(gain/mag.clamp_min(1.e-21)).clamp(0.,1.)
    def w(l):return (l[...,None]*short).sum(2)
    def avg(E,T=18.):return w(torch.softmax(-T*E,-1))
    def fit(E):
        a=torch.softmax(-22.*E,-1)
        return w(a*alpha)+(1.-(a*alpha).sum(-1,True))*nominal
    mix=.72*riskQ+.28*ste
    wt=(.85-.6*slow)
    eval0=wt*riskQ+(1.-wt)*ste
    # Directional gain estimate clipped by held-station instability.
    approx=(2.*gain*alpha-alpha.square()*mag)
    penalty=(rz-rs).abs().clamp_max(1.)
    obj=-(approx-.45*penalty)+.25*(ste-1.)
    move=(predict[:, :, None]@ext).squeeze(2)
    err=C(obs[...,hit]-move[...,hit])
    delta=C(move[...,hit]-ext[:,:,0,hit])
    k0=((err*delta).sum(-1)/v(delta).square()).clamp(-1.,.7)
    adj=lambda v0:nominal+(predict-nominal)*v0[...,None]
    fitted=(1.+k0).clamp(0.,1.)
    # Smooth attenuation based on sample support, no sign-flipped moves.
    signal=v(delta)/v(C(obs[...,hit]-ext[:,:,0,hit]))
    bound=(signal/(signal+.1))
    accept=(v(err)<v(C(obs[...,hit]-ext[:,:,0,hit])))
    second=short[:,:,CHOICE.index("Frequency")]
    waves=.65*X+.35*name("Whiten")
    heat=.55*S+.3*second+.15*name("Model")
    baseline=eval0.argmin(-1)
    hard=short[torch.arange(n,device=x.device)[:,None],torch.arange(2,device=x.device),baseline]
    add=[predict,torch.where(split,X,S),avg(riskQ),avg(ste),avg(mix),avg(eval0),.5*(X+S),
        fit(obj),avg(rs),avg(rz),hard,avg(eval0,5.),fit(.5*(rz+rs)),fit(eval0),adj(fitted),
        adj(fitted*bound),torch.where(accept[...,None],predict,nominal),
        adj(accept.double()*bound),damp*waves+slow*heat,adj(torch.full_like(fitted,.5)),waves,heat]
    everything=torch.cat([short,torch.stack(add,2)],2)
    assert len(add)==len(SUPPORT)
    estimate=everything@ext
    requested=t.unroll(Y,age)
    core=everything@forecast(requested,mat)
    return estimate,core,age,fitted,signal

def predict(h,q,k,mesh,state,rule,law,c,base,d,valid):
    data=prepare(h,q,k,mesh,c,state,rule,law,base,d,valid)
    scale,x,Q,dist=data[:4]
    z=dist[388:421]
    use=z>1.e-6
    good=z>=z[use].quantile(.55)
    peak=z>=z[use].quantile(.73)
    rank=z.argsort(descending=True).argsort()
    ref=x.new_zeros(len(x),2,len(MODES),33)
    clocks=[]
    for fold in range(FOLDS):
        mask=rank%FOLDS!=fold
        est,core,age,_,_=weights(data,mask)
        ref[...,~mask]=est[...,~mask]
        clocks.append(age+13)
    # Additionally score the deepest late holdout excluding the entire
    # group from every packet-dependent calculation simultaneously.
    def held(mask):
        ok=~mask
        est,core,age,_,_=weights(data,ok)
        return est
    deep=held(peak)
    _,core,age,gain,power=weights(data,use)
    clocks.append(age+13)
    target=Q[:,:,None,42:]-Q[:,:,None,9:42]
    def score(a,mask):
        return v(C(a[...,mask]-target[...,mask]))/v(C(target[...,mask]))
    sh=score(ref,good)
    raw=v((ref-target)[...,good])/v(target[...,good])
    ratio=sh/sh[:,:,:1].clamp_min(1.e-20)
    rate=data[9][:,None].expand(-1,2)
    lev=v(C(core-core[:,:,:1]))/v(C(core[:,:,:1]))
    vals=(sh,raw,score(ref,good&~peak),score(ref,peak),score(deep,peak),score(ref,use),
          ratio,(ratio<1.-1.e-8).double(),rate,gain,power,torch.sigmoid(10.*(.62-rate)),lev)
    return core*scale[:,None,None,None],torch.stack([f[...,None].expand_as(sh)if f.ndim==2 else f for f in vals],3),torch.stack(clocks,2)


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
            for ix in sel.split(32):
                val=predict(h[ix],q[ix],k,mesh,state[ix],rule,law,c[ix],base[ix],defects[ix],valid[ix])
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
        rows.append(dict(domain=k,version=version,mode=mode,exact=float((out["clock"][:,:,4]==np.array([13,14])).mean()),clockcv=float((out["clock"][:,:,:4]==np.array([13,14])[None,:,None]).mean()),closer=float((obj[:,6]<1.-1.e-8).mean()),movement=float((obj[:,-1]>1.e-10).mean()),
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
            print(k,ver,best["mode"],*(round(x["shape"],9)for x in (arr[0],arr[5],arr[17],arr[18],arr[-4],best)),arr[0]["exact"],arr[0]["clockcv"],round(arr[17]["deep"],8),round(arr[0]["deep"],8))
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack324_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
