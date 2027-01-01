"""H320. Is the apparent propagation error a solver effect?

Reconstruct explicit linear triangular FE actions. Evaluate incomplete
inner solves, single-precision recurrence, and a clamped boundary
on 128 histories with a rounded scale from the history profile.
Use no public target. Reuse the rate from the same inferred family.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import spectra317 as t
from .registry import ar,table,save
from .report69 import archive
b,p,e,a,D=t.b,t.p,t.e,t.a,t.D
g=a.m.g
STAGE="iter320a"
JOBS=tuple((k,kd)for kd in ("plain","jacobi","warm","float")for k in g.PANELS)
COSTS=(5,7,9,11,14,17,21,26)
FIELDS=("level","early","curvature","slope","future","late","shape","raw","clock","star","e_ratio","resid","correlation")
RADIUS=.0005


def sparse(arr,dtype):
    t=arr.tocsr()
    return torch.sparse_csr_tensor(t.indptr,t.indices,t.data,size=t.shape,device="cuda",dtype=dtype)


def batch_solve(mat,b,seed,n,precondition):
    # Each sample has an independent Krylov history. Shared SpMM only.
    z0=seed
    rd=b-mat@z0
    z=precondition*rd
    d=z.clone()
    g=(rd*z).sum(0,True)
    for j in range(n):
        q=mat@d
        r=g/(q*d).sum(0,True).clamp_min(1.e-33)
        z0=z0+r*d
        rd=rd-r*q
        z=precondition*rd
        g1=(rd*z).sum(0,True)
        d=z+(g1/g.clamp_min(1.e-33))*d
        g=g1
    return z0,rd.norm(dim=0)/b.norm(dim=0).clamp_min(1.e-14)


def setup(home,k,kind):
    xy=g.coords(home,k)
    src=np.concatenate(g.select(xy,k))
    S,M,inside,edge,tri=g.mesh(xy,k)
    dtype=torch.float if kind=="float"else D
    z=torch.as_tensor(xy,device="cuda",dtype=D)
    mass=M[inside][:,inside]
    stiff=S[inside][:,inside]
    idx=np.full(len(xy),len(inside),dtype=int)
    idx[inside]=np.arange(len(inside))
    pos=torch.as_tensor(idx[src],device="cuda",dtype=torch.long)
    return dict(m=mass,s=stiff,forcing=sparse(M[inside][:,edge],dtype),
           load=sparse(S[inside][:,edge],dtype),x=z,initial=a.m.basis(z),
           ids=inside,edge=edge,pos=pos,sites=z[src],typ=dtype)

def rounded(r):
    lg=r.log10().round()
    return 10.**lg


def integrate(z,c,law,r,kind,n,edge):
    dtype=z["typ"]
    k=5 if law else 2
    dt=float(r)/k
    S=sparse(z["s"],dtype)
    M=sparse(z["m"],dtype)
    mat=z["m"]if law else (z["m"]+dt*z["s"])
    A=M if law else sparse(mat,dtype)
    diag=torch.as_tensor(mat.diagonal(),device=c.device,dtype=dtype).reciprocal()[:,None]
    prec=diag if kind=="jacobi"else 1.
    h=(z["initial"]@c.T).to(dtype)
    x=h[z["ids"]].contiguous()
    bc=h[z["edge"]]*edge.to(dtype)[None]
    b=z["forcing"]@bc
    path=[];norms=[]
    for j in range(17*k):
        if law:
            if j==0:rhs=M@x+b-.5*dt**2*(S@x)
            else:rhs=M@(2.*x-last)-dt**2*(S@x)
        else:
            rhs=M@x
            if j==0:rhs=rhs+b
        xx,norm=batch_solve(A,rhs,x if kind=="warm"else torch.zeros_like(x),n,prec)
        last=x;x=xx
        norms.append(norm)
        if j%k==k-1:
            path.append(torch.cat([x,x[:1]*0],0)[z["pos"]].T)
    return torch.stack(path,1).double(),torch.stack(norms).double().median(0).values


def estimate(k,z,vol,ref,h,q,resid):
    dist=p.wall(k,z["sites"])
    keep=dist[:388]>=dist[:388].quantile(.68)
    m=dist[388:421]
    mask=m>=m[m>1.e-6].quantile(.55)
    levels=h[:,36:].reshape(-1,10,388)[:,1:,keep]
    err=vol[:,:9,:388][:,:,keep]-levels
    e0=ref[:,:9,:388][:,:,keep]-levels
    eps=err.diff(dim=1)
    delta=vol[:,:9,:388][:,:,keep]-ref[:,:9,:388][:,:,keep]
    z0=-e0.flatten(1)
    dn=delta.flatten(1)
    fv=lambda u:u.flatten(1).norm(dim=1).clamp_min(1.e-20)
    vec=lambda u:u.norm(dim=-1).clamp_min(1.e-17)
    slope=fv(eps)/fv(levels.diff(dim=1))
    late=fv(err[:,7:])/fv(levels[:,7:])
    ratio=fv(eps.diff(dim=1))/fv(eps)
    corr=(z0*dn).sum(1)/fv(z0)/fv(dn)
    gain=fv(err)/fv(e0)
    _,P,Y=t.t.sample(vol[...,None])
    age=t.l.estimate(q,P[...,0],m,m>1.e-6).argmin(2)
    V=t.t.unroll(P[...,0],age)
    pr=t.t.unroll(Y[...,0],age)
    dx=(V[...,42:]-V[...,9:42])[...,mask]
    dt=(q[...,42:]-q[...,9:42])[...,mask]
    ground=t.t.center(dt);est=t.t.center(dx)
    fields=(fv(err)/fv(levels),fv(err[:,:3])/fv(levels[:,:3]),fv(eps.diff(dim=1))/fv(levels),
           slope,late,vec((V-q)[...,42:][...,mask])/vec(q[...,42:][...,mask]),
           vec(est-ground)/vec(ground),vec(dx-dt)/vec(dt),
           (age+13==age.new_tensor([13,14])).double(),ratio,gain,resid,corr)
    return torch.stack([v[:,None].expand(-1,2)if v.ndim==1 else v for v in fields],2),pr


@torch.no_grad()
def run(root,home,i):
    k,kind=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    u=torch.arange(128,device=c.device)
    h=h[u];q=q[u];c=c[u]
    law=int(info[0,9])
    assert (info[u,9]==law).all()
    rule="step5"if law else "step2"
    ctx=aux[u,p.RULES.index(rule)*4+3,0]
    r=rounded(ctx[:,0])
    assert (r==r[0]).all() and (ctx[:,2]==0).all()
    source=c@ref["coeff"].T+ctx[:,3:4]*(c@ref["edge"].T)
    start=a.m.tick()
    base=p.forward(ref,source,law,r,ctx[:,2],rule,torch.arange(2.,19.,device=h.device,dtype=D),slice(None))
    z=setup(home,k,kind)
    rows=[]
    for n in (0,*COSTS):
        if not n:vol=base;res=r*0
        else:vol,res=integrate(z,c,law,r[0],kind,n,ctx[:,3])
        diag,pr=estimate(k,z,vol,base,h,q,res)
        assert diag.isfinite().all() and pr.isfinite().all()
        v=diag.flatten(0,1).median(0).values.cpu().tolist()
        rows.append(dict(panel=k,kind=kind,it=n,seconds=a.m.tick()-start,**dict(zip(FIELDS,v))))
        print(k,kind,n,round(v[10],6),round(v[6],7),round(a.m.tick()-start,2),flush=True)
    ar.put(root/f"{i}.json",dict(source=b.SOURCE,rows=rows,seconds=a.m.tick()-start))
    print("end",i,flush=True)


def seal(root,home):
    x=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for item in x for r in item["rows"]]
    table(root/"diagnostic.csv",rows)
    for obj in x:
        rec=obj["rows"]
        best=min(rec,key=lambda r:r["level"])
        print(best["panel"],best["kind"],best["it"],*[round(best[j],8)for j in ("level","curvature","shape","star","e_ratio","correlation")],
              "sec",round(obj["seconds"],2))
    archive(home,root,["diagnostic.csv"],"pack320_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
