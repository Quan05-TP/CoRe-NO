"""H332. Test covariance protection on entire disjoint groups of exterior sensors.

Separate predictions that move the target from those that can explain
only exterior readings. Whiten the implied exterior covariance, SVD the
cross-covariance, and protect each scalar predictive covariance against
a possible signed mismatch. The risk claim is conditional, not pointwise.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import shield326 as h0,subspace330 as r
from .registry import ar,save,table
from .report69 import archive
u,s,p,m,t,b,e,a,D=h0.u,h0.s,h0.p,h0.m,h0.t,h0.b,h0.e,h0.a,h0.D
C=t.center
v=u.vector
STAGE="rings332a"
JOBS=t.JOBS
SOURCE="c8e663910eacf63af9c58836e15da8b8578738c0f6a782e7bbc2c96cf250a07c"
MODES=("Base","Rounded","Hindcast","Sine","Mixed","Consensus","Profile","Guarded",
       "Transport","Shield","Clean","Nuisance","Full","Unit","Inflated","Stable",
       "Adversarial","Flexible","Credible","AllSites","Near","Shrink","Diffuse","Uniform",
       "Structural","Smooth","Kernel","Mass","Difference","Coupled","Protect","Reject",
       "Risk","Shared","Late","Blend","Weak","Choice","Law","Auto")
FIELDS=("hold","raw","mean","squared","ratio","win","motion","premise","mse","improvement","bound","valid")
RINGS=("deep","mid","alternating","front")


def select(data,mask):
    scale,x,Q,dist,P,Y,mat,va,fn,osc,fa,fb,noise,flare=data
    inc=P[...,42:,:]-P[...,9:42,:]
    true=Q[...,42:]-Q[...,9:42]
    target=inc[:,:,mask,:]
    # Evaluate the physical covariance at the actual withheld target size.
    new=(*data[:5],target,*data[6:])
    return new,true[...,mask]


def probe(data,mask,law,audit):
    allow=(data[3][388:421]>1.e-6)&~mask
    sample,truth=select(data,mask)
    _,pred,age,stats=r.apply(sample,allow,law)
    if audit:
        v0=sample[2].clone()
        # All measured values at withheld sites including t-2 disappear
        # from the allowed evidence. Validate with corrupted replacements.
        replace=torch.cat([mask[:9],mask,mask])
        v0[...,replace]=v0[...,replace]*(-35.)+.035
        u=(*sample[:2],v0,*sample[3:])
        _,copy,clk,_=r.apply(u,allow,law)
        torch.testing.assert_close(pred,copy,atol=1.e-11,rtol=1.e-10)
        assert torch.equal(age,clk)
    dy=pred-truth[:,:,None]
    sh=v(C(dy))/v(C(truth))[:,:,None]
    raw=v(dy)/v(truth)[:,:,None]
    avg=v(dy.mean(-1,True))*float(dy.size(-1))**.5/v(truth)[:,:,None]
    sq=dy.square().sum(-1)*data[0][:,None,None].square()
    ref=MODES.index("Profile")
    ratio=sh/sh[:,:,ref:ref+1].clamp_min(1.e-16)
    inc=v(C(pred-pred[:,:,ref:ref+1]))/v(C(truth))[:,:,None]
    gain=sq[:,:,ref:ref+1]-sq
    lower=stats[-1][:,:,None]
    scores=(sh,raw,avg,sq,ratio,(ratio<1.-1.e-7).double(),inc,stats[1][:,:,None],
        sq,gain,lower,(gain>=lower).double())
    return torch.stack([g.expand_as(sh)for g in scores],3),age+13


def predict(h,q,k,mesh,state,rule,law,c,base,d,valid,audit=False):
    data=r.prepare(h,q,k,mesh,state,rule,law,c,base,d,valid)
    z=data[3][388:421]
    keep=z>1.e-6
    near=z>=z[keep].quantile(.55)
    deep=z>=z[keep].quantile(.73)
    mid=near&~deep
    rank=z.argsort(descending=True).argsort()
    front=rank<5
    masks=[deep,mid,near&(rank%2==1),front]
    vals=[probe(data,mask,law,audit)for mask in masks]
    return tuple(torch.stack(v,2)for v in zip(*vals))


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
    out={k:torch.cat(v,0)[order].cpu().numpy()for k,v in zip(("metrics","clock"),zip(*values))}
    elapsed=a.m.tick()-start
    rows=[]
    for ir,name in enumerate(RINGS):
        for j,mode in enumerate(MODES):
            obj=out["metrics"][:,:,ir,j].reshape(-1,len(FIELDS))
            values=np.median(obj,0)
            values[8:]=obj[:,8:].mean(0)
            rows.append(dict(domain=k,version=version,mask=name,mode=mode,
              clock=float((out["clock"][:,:,ir]==np.array([13,14])).mean()),
              **dict(zip(FIELDS,values.tolist()))))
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
            arr=[t for t in rows if t["domain"]==k and t["version"]==ver and t["mask"]=="deep"]
            best=min(arr,key=lambda r:r["hold"])
            print(k,ver,best["mode"],*(round(arr[j]["hold"],9)for j in (0,1,2,6,11,13,14,15,16,18,30)),round(best["hold"],10),arr[13]["improvement"],arr[13]["bound"])
    table(root/"report.csv",rows)
    table(root/"times.csv",timing)
    ar.put(root/"sealed.json",dict(files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=t.HYPOS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["report.csv","times.csv","sealed.json"],"pack332_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
