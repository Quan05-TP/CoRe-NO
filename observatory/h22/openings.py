"""Sensor design using the hidden responses of a separate simulation bank.

A candidate medium *pair* shares its actual excitation. This is a
lower-bound experiment even with an oracle revealing the pair and the
source. It does not give an upper bound on arbitrary unknown systems.
"""
import math,time,json,sys
from pathlib import Path
import numpy as np
from . import bank as B,crosswave as C,twins as T,refine as R

def instruments():
    # Include the union of the two legacy arrays. Add all aligned points
    # of the first external ring at the six latest archived times.
    grid=json.loads(Path(__file__).with_name("geometry.json").read_bytes())["grid"]
    known=set(map(tuple,grid))
    candidates=[]
    for delta in range(6):
        for side in (4,15):
            for i in range(5,15):
                for a,b in ((side,i),(i,side)):
                    r=(a,b,-delta)
                    if r not in known:
                        candidates.append(r)
    return np.asarray(list(map(tuple,grid))+candidates)

def measurement(A,h):
    a,b,t=A.T
    x=h[-15:][12+t,a,b]
    y=h[-1,8:12,8:12]-h[-2,8:12,8:12]
    return np.concatenate([x,y.ravel()]).astype(float)

def make(n,layer,seed,size=14,refine=2):
    plan=instruments()
    u=T.shapes(n,T.centres(size))
    a,b=R.material(seed,layer,n)
    cut=18 if layer else 13
    steps=math.ceil(max(a.max(),b.max())*n/(20.*.485))*refine
    def responses(w):
        c=(w*n/(20.*steps)).astype("f4")
        return np.stack([measurement(plan,C.run(x.astype("f4"),c,steps,cut+3))for x in u]).T
    left=responses(a)
    right=responses(b)
    half=.5*(left-right)
    both=.5*(left+right)
    # 16-dimensional Euclidean norm equals spatial RMS upon division by four.
    return dict(A=half[:-16],Y=half[-16:]/4.,C=both[:-16],D=both[-16:]/4.,
                layer=int(layer),seed=seed,n=n,size=size,steps=steps)

def design(A,Y,reg=.0002,mode="Target",count=75,allowed=None,pilot=16):
    # [prior, candidate, excitation]. Normalize weights by squared
    # target sensitivity to avoid tuning only for the fastest media.
    if mode not in ("Target","Direct","Volume","Novelty","Worst","Gap"):raise ValueError(mode)
    if reg<=0:raise ValueError("regularizer")
    ns,nc,n=A.shape
    possible=np.arange(nc)if allowed is None else np.asarray(allowed)
    if len(set(possible))!=len(possible)or len(possible)<count or min(possible)<0 or max(possible)>=nc:
        raise ValueError("menu")
    if not set(range(pilot))<=set(possible):raise ValueError("pilot")
    used=[]
    live=np.zeros(nc,dtype=bool)
    live[possible]=True
    # K, L and G are the posterior exterior, mixed and hidden Gramians.
    K=A@A.transpose(0,2,1)
    L=Y@A.transpose(0,2,1)
    G=Y@Y.transpose(0,2,1)
    trace=np.trace(G,axis1=1,axis2=2).clip(1.e-20)
    for k in range(count):
        diag=K.diagonal(axis1=1,axis2=2).clip(0.)
        if k<pilot:j=k
        else:
            score=(L*L).sum(1)/(reg+diag)/trace[:,None]
            if mode=="Volume":score=np.log1p(diag/reg)
            if mode=="Novelty":score=(K*K).sum(1)/(reg+diag)
            if mode=="Gap":score=score*np.trace(G,axis1=1,axis2=2)[:,None]/trace[:,None]
            if mode=="Worst":
                _,v=np.linalg.eigh(G)
                score=(v[:,:,-1,None]*L).sum(1)**2/(reg+diag)/trace[:,None]
            j=int(np.where(live,score.mean(0),-np.inf).argmax())
        if not live[j]:raise AssertionError("duplicate")
        live[j]=False
        used.append(j)
        scale=np.sqrt(reg+diag[:,j])[:,None]
        a=K[:,:,j]/scale
        b=L[:,:,j]/scale
        K-=a[:,:,None]*a[:,None]
        L-=b[:,:,None]*a[:,None]
        G-=b[:,:,None]*b[:,None]
    return np.array(used),G

def evaluate(A,Y,S,reg=.0002):
    v=A[S]
    u=T.kernel(v)
    M=Y@Y.T
    sub=Y@u
    H=v@Y.T
    W=np.linalg.solve(v@v.T+np.eye(len(S))*reg,H)
    R=M-H.T@W
    t=np.linalg.norm(Y,2)
    ev,U=np.linalg.eigh(R)
    # For unit energy and |A_s w| <= e elementwise.
    # z^T(I+A^T A / reg)z <= 1+|S|e^2/reg.
    out=dict(worst=float(np.linalg.norm(sub,2)/t),mean=float((sub*sub).sum()/np.trace(M)),
             trace=float(np.trace(R)/np.trace(M)),
             radius=float(np.sqrt(max(ev[-1],0.))/t))
    for eps in (.00001,.0001,.001,.01):
        out["upper"+str(eps)]=min(1.,out["radius"]*math.sqrt(1.+len(S)*eps**2/reg))
    w=u@np.linalg.svd(sub,full_matrices=False)[2][0]
    out["residual"]=float(np.max(np.abs(v@w)))
    return out

def positions():
    return {k:B.geometry(k)[1]for k in B.MODES}

def create(path,start,count,n=80):
    path.mkdir(exist_ok=True,parents=True)
    tic=time.perf_counter()
    for j in range(start,start+count):
        for i in range(2):
            seed=63928131+341*j+i
            f=path/f"grid{n}_{j:02d}_{i}.npz"
            if f.exists():raise FileExistsError(f)
            r=make(n,bool(i),seed)
            if not np.isfinite(r["A"]).all()or not np.isfinite(r["Y"]).all():raise ValueError(seed)
            with f.open("xb")as o:np.savez(o,**r)
            print(j,i,n,r['A'].shape,'time',round(time.perf_counter()-tic,2),flush=True)

def read(path,indices,n):
    return [dict(np.load(path/f"grid{n}_{j:02d}_{i}.npz",allow_pickle=False))for j in indices for i in range(2)]

def fit(records):
    mats=lambda key:np.stack([z[key]for z in records])
    A,Y,C,D=map(mats,("A","Y","C","D"))
    rng=np.random.default_rng(75327)
    layouts=positions()
    for j in range(16):
        layouts["rand"+str(j)]=np.r_[np.arange(16),rng.choice(np.arange(16,A.shape[1]),59,replace=False)]
    # Direct designs for either real world rather than the coupled difference.
    for kind in ("Direct","Target","Worst","Volume","Novelty","Gap"):
        if kind=="Direct":
            X,Z=np.concatenate([C+A,C-A]),np.concatenate([D+Y,D-Y])
        else:X,Z=A,Y
        q=design(X,Z,mode=kind)[0]
        layouts[kind]=q
    layouts["Within"]=design(A,Y,allowed=np.arange(124))[0]
    layouts["RidgeLow"]=design(A,Y,reg=.000002)[0]
    layouts["RidgeHigh"]=design(A,Y,reg=.02)[0]
    return layouts

def score(layouts,cases):
    truth=[]
    for t in cases:
        s=dict(seed=int(t["seed"]),layer=bool(t["layer"]),grid=int(t["n"]),conditions={})
        for name,ids in layouts.items():
            s["conditions"][name]=evaluate(t["A"],t["Y"],ids)
        truth.append(s)
    return truth

def train(path,out):
    if out.exists():raise FileExistsError(out)
    tic=time.perf_counter()
    layouts=fit(read(path,range(6),80))
    doc=dict(coords=instruments().tolist(),designs={k:q.tolist()for k,q in layouts.items()})
    with out.open("x")as f:json.dump(doc,f,allow_nan=False)
    print("frozen",len(layouts),round(time.perf_counter()-tic,2),flush=True)

def test(path,pin,config,out,grid):
    from .panel import digest
    if digest(config)!=pin:raise ValueError("missing pin")
    a=json.loads(config.read_bytes())
    if a["coords"]!=instruments().tolist():raise ValueError("geometry")
    layouts={k:np.asarray(v)for k,v in a["designs"].items()}
    if not all(len(set(q))==len(q)==75 and np.array_equal(q[:16],np.arange(16))for q in layouts.values()):
        raise ValueError("fixed budget")
    d=score(layouts,read(path,range(6,14),grid))
    with out.open("x")as f:json.dump(dict(layout=pin,scores=d),f,allow_nan=False,indent=1)
    for key in (*positions(),"Target","Worst","Gap","Within","Direct","Novelty","Volume","RidgeLow","RidgeHigh"):
        print(key,np.round([np.mean([r["conditions"][key][i]for r in d])for i in
            ("worst","mean","trace","upper0.0001","upper0.001")],5),flush=True)

if __name__=="__main__":
    a=sys.argv
    if a[1]=="create":create(Path(a[2]),*map(int,a[3:]))
    elif a[1]=="train":train(*map(Path,a[2:]))
    elif a[1]=="test":test(Path(a[2]),a[3],Path(a[4]),Path(a[5]),int(a[6]))
    else:raise ValueError("stage")
