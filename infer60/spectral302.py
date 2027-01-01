"""H302. Exterior-only propagation selection, no access to stored interior states."""
from pathlib import Path
import numpy as np,torch,sys
from . import system300 as m
from .registry import ar,table,save
from .report69 import archive
D=torch.float64
STAGE="profile302a"
SOURCE="49cd5d0943dc290e935cfda39ae11fd24af81adb068db7125be9174b838db428"
JOBS=m.JOBS
MODES=("wave","heat")


def inputs(home,k,key):
    root=home/"observe301a"
    assert ar.stamp(root/"inventory.json")==key
    m0=ar.get(root/"inventory.json")[k]
    assert m0["design"]==m.FROZEN[k]
    raw=ar.load(root/"exterior"/(k+".npz"),m0["exterior"])
    assert set(raw)=={"h","q"}
    return [torch.as_tensor(raw[f],device="cuda",dtype=D)for f in ("h","q")]


def load(home,k,typ):
    root=home/m.ROOT
    assert ar.stamp(root/"sealed.json")==SOURCE
    f=m.name(root,k,typ)
    s=ar.load(f,ar.get(root/"sealed.json")["files"][f.name])
    return {k:torch.as_tensor(x,device="cuda",dtype=D)for k,x in s.items()}


def factors(lam,steps,rate,law):
    # Rate is the elapsed propagation scale over a stored frame.
    r=rate[:,None,None]*steps[None,:,None]
    if law=="wave":return (lam.sqrt()[None,None]*r).cos()
    if law=="heat":return (-lam[None,None]*r).exp()
    raise ValueError(law)


def design(z,rate,law,columns,steps,sites,edge=0.):
    basis=z["coeff"][:,columns]
    if edge:basis=basis+edge*z["edge"][:,columns]
    R=factors(z["rate"],steps,rate,law)
    return z["projection"][sites]@(basis*R[...,None])


def banks(z):
    # Same sweep on both domains, per sample. No pooling to choose grid.
    device=z["coeff"].device
    log=lambda a,b,n:torch.exp(torch.linspace(np.log(a),np.log(b),n,dtype=D,device=device))
    for law,rate in (("wave",log(.0005,.075,59)),("heat",log(1.e-6,.005,67))):
        for off in range(4):
            indices=torch.arange(100*off,100*(off+1),device=device)
            for r in rate.split(4):
                yield law,r,off,indices


def norm(v):return v.norm(dim=-1)


def ridge(A,weight):
    n=A.shape[-1]
    G=A.mT@A
    G=G+torch.diag_embed((G.diagonal(dim1=-1,dim2=-2)+1.)*weight)
    L,info=torch.linalg.cholesky_ex(G)
    if bool(info.any()):raise ArithmeticError('nonpositive Gram')
    return torch.cholesky_solve(A.mT,L)


def fit(H,A):
    # Each row fits one trajectory. The last two exterior frames are
    # predicted by the first eight. Full-history refits are a later step.
    train=H[:,:-776]
    B=A[:,:-776]
    x=train@ridge(B,1.e-7).mT
    hold=(x@A[:,-776:].mT-H[:,-776:]).norm(dim=2)
    err=(x@B.mT-train).norm(dim=2)
    fit=err+.8*hold
    return fit,hold,err


@torch.no_grad()
def run(root,home,i,key):
    k,typ=JOBS[i]
    z=load(home,k,typ)
    h,q=inputs(home,k,key)
    torch.backends.cuda.matmul.allow_tf32=False
    amp=norm(h)[:,None].clamp_min(1.e-14)
    h=h/amp
    steps=torch.arange(1,11,device=h.device,dtype=D)
    mask=(norm(z["projection"][:36])>0).double()
    elapsed=m.tick()
    out=[]
    for law,rate,offset,cols in banks(z):
        R=design(z,rate,law,cols,steps,slice(388))
        edge=z["initial"][:36,cols]*mask[:,None]
        A=torch.cat([edge[None].expand(len(rate),-1,-1),R.flatten(1,2)],1)
        for diagonal in (False,True):
            a=A[:,:,::11]if diagonal else A
            score,held,err=fit(h,a)
            v=torch.stack([score,held,err],-1)
            side=torch.stack([rate,rate*0+MODES.index(law),rate*0+offset,rate*0+diagonal],-1)
            out.append(torch.cat([v,side[:,None].expand(-1,len(h),-1)],-1))
        if len(out)%60==0:print("trial",i,len(out),round(m.tick()-elapsed,2),flush=True)
    t=torch.cat(out,0).transpose(0,1).contiguous()
    assert t.isfinite().all()
    idx=t[:,:,0].argmin(1)
    val=t[torch.arange(len(t),device=t.device),idx]
    print(k,typ,"medians",val.median(0).values.tolist(),round(m.tick()-elapsed,2),flush=True)
    rows=[]
    for j,law in enumerate(MODES):
        for u in range(4):
            for o in range(2):
                legal=(t[0,:,4]==j)&(t[0,:,5]==u)&(t[0,:,6]==o)
                q=t[:,legal]
                best=q[torch.arange(len(q),device=q.device),q[:,:,0].argmin(1)]
                rows.append(dict(panel=k,mesh=typ,law=law,phase=u,diagonal=o,risk=float(best[:,0].median()),
                           med=float(best[:,3].median()),fraction=float(((val[:,4:]==best[:,4:]).all(1)).double().mean()),
                           hold=float(best[:,1].median()),train=float(best[:,2].median())))
    f=root/f"{i}.npz"
    sha=save(f,profile=t.cpu().numpy())
    ar.put(f.with_suffix(".json"),dict(input=key,solver=SOURCE,sha=sha,n=len(h),seconds=m.tick()-elapsed,info=rows))
    print("end",i,flush=True)


def seal(root,home,key):
    rows=[]
    files={}
    for i in range(8):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert meta["input"]==key and meta["solver"]==SOURCE and ar.stamp(f)==meta["sha"]
        files[str(i)]=meta["sha"]
        rows+=meta["info"]
    table(root/"exterior.csv",rows)
    for k in m.g.PANELS:
        print(k,sorted([r for r in rows if r["panel"]==k],key=lambda a:a["risk"])[:2])
    ar.put(root/"sealed.json",dict(matrix=SOURCE,input=key,files=files))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["exterior.csv","sealed.json"],"pack302_")


if __name__=="__main__":
    name,path,i,key=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path),key)
    else:run(Path(name),Path(path),int(i),key)
