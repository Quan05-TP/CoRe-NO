"""H316. Verify H315 in response coordinates, select measurements of a contrast.

Controlled design on fixed linear systems, with no access to public data.
Count two latest scalar measurements at each selected site. Use the same
scale for every subset, including the same nine common earlier observations.
"""
from pathlib import Path
import sys,numpy as np,torch
from . import blind315 as b
from .registry import ar,table
from .report69 import archive
a=b.a
D=b.D
STAGE="stable316a"
SCORES=("contrastE","contrastA","entropy","wall","near","spaced","random0","random1","random2","random3")
CUTS=(0,1,4,8,12,16)


def decompose(A):
    import scipy.linalg as sl
    # GPU gesvd has high workspace use for tall skinny matrices.
    s,v=sl.svd(A.cpu().numpy(),full_matrices=False,check_finite=True,lapack_driver="gesdd")[1:]
    return A.new_tensor(s),A.new_tensor(v)


def factorized(A):
    s,v=decompose(A)
    def solve(_,B,lam):
        return (B@v.T*(lam/(lam+s.square()))[None])@v
    return solve


def cov(A,Z,sig,small):
    # In large dimension, compute the covariance as a sum of two PSD terms
    # instead of subtracting two nearly equal quantities.
    if small:
        s,v=decompose(A)
        W=(Z@v.T)*(sig/(s.square()+sig**2).sqrt())
        return W@W.T
    G=A@A.T
    G.diagonal().add_(sig**2)
    Q=torch.linalg.solve(G,A@Z.T).T
    W=Z-Q@A
    return W@W.T+(sig**2)*(Q@Q.T)


def choose(K,sig,wall,center,points,method,seed):
    n=len(wall)
    remain=list(range(n))
    order=[]
    rand=np.random.default_rng(seed)
    out=[]
    def quantities(M):
        return np.maximum(0.,np.linalg.eigvalsh(M)[...,-1])**.5,np.trace(M,axis1=-2,axis2=-1)
    for m in range(max(CUTS)+1):
        if m in CUTS:
            r,s=quantities(K[:16,:16])
            out.append(dict(design=method,count=m,worst=float(r),rms=float(max(s,0.)**.5),
                        selected="-".join(map(str,order))))
        if m==max(CUTS):break
        ids=np.asarray(remain)
        ix=16+2*ids[:,None]+np.arange(2)
        M=K[ix[:,:,None],ix[:,None,:]]+np.eye(2)*sig**2
        U=np.linalg.cholesky(M)
        rows=K[ix]
        W=np.linalg.inv(U)@rows
        if method=="entropy":j=np.log(np.diagonal(U,axis1=1,axis2=2)).sum(1).argmax()
        elif method=="contrastA":j=np.square(W[:,:,:16]).sum((1,2)).argmax()
        elif method=="contrastE":
            R=W[:,:,:16]
            j=quantities(K[None,:16,:16]-R.transpose(0,2,1)@R)[0].argmin()
        elif method=="wall":j=wall[ids].argmax()
        elif method=="near":j=center[ids].argmin()
        elif method=="spaced":
            if not order:j=center[ids].argmin()
            else:j=np.linalg.norm(points[ids,None]-points[None,order],axis=-1).min(1).argmax()
        else:j=rand.integers(len(ids))
        K=K-W[j].T@W[j]
        K=.5*(K+K.T)
        order.append(remain.pop(j))
    return out


def normalize(prior,z,A,B,Q):
    if prior in ("square","diagonal","more"):
        ids=a.columns("square"if prior=="more"else prior,{"diagonal":16,"square":10,"more":12}[prior],A.device)
        H=z["coeff"][:,ids]
        return A@H,B@H,[q@H for q in Q]
    if prior=="low":
        return A[:,:512],B[:,:512],[q[:,:512]for q in Q]
    w=1. if prior=="mass" else (1.+z["rate"]/50.).reciprocal()
    return A*w,B*w,[q*w for q in Q]


@torch.no_grad()
def run(root,home,i):
    k,law,T=b.JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    z=a.load(home,k,"consistent",b.e.SOURCE)
    t=a.m.tick()
    A,late,C,n=b.experiment(z,k,law,T)
    rows=[];designs=[]
    w=b.p.wall(k,z["xy"])[388:421]
    ix=torch.where(w>1.e-6)[0]
    pts=z["xy"][388:421][ix].cpu().numpy()
    center=np.linalg.norm(pts-(.5 if k=="Disk"else 1.-.5**.5),axis=-1)
    assert len(ix)>=16
    for prior in b.PRIOR:
        prop=dict(domain=k,law=a.NAMES[law],T=T)
        X,B,Q=normalize(prior,z,A,C,late)
        small=X.shape[1]<=512
        if small:
            for band,add in zip(b.BANDS,Q):
                H=torch.cat([X,add])
                sol=factorized(H/H.square().sum(1).mean().sqrt())
                v=b.diagnostic(H,B,prior,sol)
                rows.extend(dict(**prop,band=band,**r)for r in v)
        rms=X.square().sum(1).mean().sqrt()
        top=b.norm_max(B)
        Y=Q[-1]
        H=torch.cat([X,Y[:9]])/rms
        P=torch.stack([Y[9+ix],Y[42+ix]],1).flatten(0,1)/rms
        R=torch.cat([B/top,P])
        for sig in (.01,.0001):
            K=cov(H,R,sig,small).cpu().numpy()
            refs=[]
            for j,method in enumerate(SCORES):
                cuts=choose(K.copy(),sig,w[ix].cpu().numpy(),center,pts,method,76171+j)
                for d in cuts:
                    ids=list(map(int,d["selected"].split("-")))if d["selected"]else[]
                    d["selected"]="-".join(str(int(x))for x in ix[ids].tolist())
                    d["reduction"]=1.-d["worst"]/max(cuts[0]["worst"],1.e-30)
                    d["trace_gain"]=1.-(d["rms"]/max(cuts[0]["rms"],1.e-30))**2
                    assert d["reduction"]>=-1.e-6
                    designs.append(dict(**prop,prior=prior,sigma=sig,candidates=len(ix),
                              input_scale=float(rms),target_scale=float(top),**d))
        print(k,law,T,prior,round(a.m.tick()-t,2),flush=True)
    ar.put(root/f"{i}.json",dict(source=b.e.SOURCE,rows=rows,designs=designs,seconds=a.m.tick()-t))
    print("end",i,flush=True)


def seal(root,home):
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for q in data for r in q["rows"]]
    designs=[r for q in data for r in q["designs"]]
    table(root/"bounds.csv",rows);table(root/"design.csv",designs)
    print("conditions",len(rows),"discrepancies",sum(1-j["stable"]for j in rows),"max",max(r["gap"]for r in rows))
    for prior in b.PRIOR:
        rr=[d for d in designs if d["prior"]==prior and d["count"]==8]
        x=np.array([[d["reduction"]for d in rr if d["design"]==j]for j in SCORES])
        print(prior,"means",*np.round(x.mean(1)[:6],6),"E beats D",int((x[0]>x[2]+1.e-9).sum()))
    print("seconds",*[round(v["seconds"],2)for v in data])
    archive(home,root,["bounds.csv","design.csv"],"pack316_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
