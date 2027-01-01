"""H315. Conditional stability and counterexamples for the native instruments.

No public signal arrays. Tests whether a known propagator and time
suffice without a strong source prior. Compare late sensor designs of
the same cardinality by an exact worst-case support calculation.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import local307 as p
from .registry import ar,table
from .report69 import archive
e=p.e
a=e.a
D=p.D
STAGE="blind315a"
JOBS=tuple((k,law,T)for k in a.m.g.PANELS for law in (0,1)for T in (13,17))
# Restrict priors in the worst-case calculation, keep the same sensors.
PRIOR=("diagonal","square","more","low","smooth","mass")
LAM=(.01,.0001,.000001)
BANDS=("history","shallow","deep","complete")
# First 36 are duplicates. Keep both exactly as in the measurement norm.


def experiment(z,k,law,T):
    co=z["projection"]
    device=co.device
    n=co.shape[1]
    rate=co.new_tensor([.01 if law else .0001])
    times=torch.arange(0,T,device=device,dtype=D)[None]
    factor=p.evolve(z["rate"],rate,law,"step5"if law else "step2",times)[0]
    # Frame t=1 is the initial state. Set initial boundary displacement
    # to zero in this family. Include the instrument's repeated readings.
    A=torch.cat([co[:36],(co[:388][None]*factor[:10,None]).flatten(0,1)])
    q=torch.cat([co[388:397]*factor[-3],co[388:421]*factor[-2],co[388:421]*factor[-1]])
    y=co[421:]*(factor[-1]-factor[-2])[None]
    C=y-y.mean(0)
    d=p.wall(k,z["xy"])[388:421]
    # Nine common earlier readings, 16 distinct sites on each of the last
    # two times. Equal budget and exclude clamped sites from both subsets.
    keep=torch.where(d>1.e-6)[0]
    m=min(16,len(keep)//2)
    order=keep[d[keep].argsort()]
    late=[q[:0]]
    for idx in (order[:m],order[-m:]):
        late.append(torch.cat([q[:9],q[idx+9],q[idx+42]]))
    late.append(q)
    return A,late,C,n


def spectral(B):
    H=(B+B.T)*.5
    v,u=torch.linalg.eigh(H)
    return v[-1].clamp_min(0.).sqrt(),u[:,-1]


def norm_max(X):
    return spectral(X@X.T)[0]


def small(A,B,lam):
    n=A.shape[1]
    G=A.T@A+lam*torch.eye(n,dtype=D,device=A.device)
    return ((torch.linalg.solve(G,B.T)).T)*lam


def large(A,B,lam):
    G=A@A.T
    G.diagonal().add_(lam)
    return B-torch.linalg.solve(G,A@B.T).T@A


def diagnostic(A,B,kind,alg):
    # For ||x||^2 + ||Ax||^2/lambda <= 1, maximize ||Bx||. Normalize A
    # and B individually by their RMS row lengths, retaining zero rows.
    C=A.square().sum(1).mean().sqrt()
    A=A/C
    top=norm_max(B)
    B=B/top
    prior=B.shape[1]
    assert float(top)>0.
    out=[]
    for sig in LAM:
        lam=sig**2
        W=alg(A,B,lam)
        v,j=spectral(W@B.T)
        x=W.T@j
        scale=(x.square().sum()+(A@x).square().sum()/lam).sqrt().clamp_min(1.e-23)
        x=x/scale
        # Achieved objective is always a lower bound even if the solve
        # is inaccurate. Recompute in the actual forward operators.
        eta=(A@x).norm()
        val=(B@x).norm()
        stat=abs(float(v-val))
        out.append(dict(prior=kind,dimension=prior,rows=len(A),sigma=sig,input_scale=float(C),target_scale=float(top),
                upper_exact_arithmetic=float(v),attained=float(val),gap=stat,hidden_norm=float(x.norm()),
                sensor=float(eta),error_min=float(top*val),stable=int(stat<2.e-4)))
    return out


def exact(A,B):
    # A numerical proximity witness. It proves a minimax lower bound at the
    # reported observation tolerance. Do not call a tiny number exact zero.
    m=A.square().sum(1).mean().sqrt()
    G=A/m
    scale=norm_max(B)
    Y=B/scale
    raw=large(G,Y,1.e-9)
    r,v=spectral(raw@Y.T)
    x=raw.T@v
    x=x/x.norm()
    # Refine by projecting away measured components again. Preserve the
    # witness yielding the largest contrast under each explicit tolerance.
    out=[]
    for it in range(4):
        t=(G@x).norm()
        y=(Y@x).norm()
        out.append(dict(iteration=it,rank_upper=min(A.shape),null_min=max(0,A.shape[1]-A.shape[0]),
                 signal=float(y),exterior=float(t),mass=float(x.norm()),maximum=float(scale),
                 minrisk=float(y*scale),tol=float(m*t),difference=float((2.*G@x).norm())))
        if it<3:
            x=large(G,x[None],1.e-9)[0]
            x=x/x.norm()
    return out


@torch.no_grad()
def run(root,home,i):
    k,law,T=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    z=a.load(home,k,"consistent",e.SOURCE)
    t=a.m.tick()
    A,late,C,n=experiment(z,k,law,T)
    rows=[];twins=[]
    for kind in PRIOR:
        if kind in ("square","diagonal","more"):
            ids=a.columns("square"if kind=="more"else kind,{"diagonal":16,"square":10,"more":12}[kind],A.device)
            H=z["coeff"][:,ids]
            x=A@H
            y=C@H
            packet=[t0@H for t0 in late]
            alg=small
        elif kind=="low":
            x=A[:,:512]
            y=C[:,:512]
            packet=[t0[:,:512]for t0 in late]
            alg=small
        else:
            w=1. if kind=="mass" else (1.+z["rate"]/50.).reciprocal()
            x=A*w;y=C*w;packet=[t0*w for t0 in late]
            alg=large
        for band,add in zip(BANDS,packet):
            X=torch.cat([x,add])
            prop=dict(domain=k,law=a.NAMES[law],T=T,band=band)
            v=diagnostic(X,y,kind,alg)
            rows.extend(dict(**prop,**r)for r in v)
            if band=="complete" and kind in ("mass","smooth"):
                twins.extend(dict(**prop,prior=kind,**r)for r in exact(X,y))
        print(k,law,T,kind,round(a.m.tick()-t,2),flush=True)
    ar.put(root/f"{i}.json",dict(source=e.SOURCE,rows=rows,twins=twins,seconds=a.m.tick()-t))
    print("end",i,flush=True)


def seal(root,home):
    data=[ar.get(root/f"{i}.json")for i in range(8)]
    rows=[r for q in data for r in q["rows"]]
    twins=[r for q in data for r in q["twins"]]
    table(root/"bounds.csv",rows);table(root/"twins.csv",twins)
    print("conditions",len(rows),"discrepancies",sum(1-j["stable"]for j in rows))
    for k,law,T in JOBS:
        x=[z for z in rows if z["domain"]==k and z["law"]==a.NAMES[law] and z["T"]==T and z["band"]=="complete"and z["sigma"]==.0001]
        y=[z for z in twins if z["domain"]==k and z["law"]==a.NAMES[law] and z["T"]==T and z["prior"]=="mass"][-1]
        print(k,law,T,*(round(z["attained"],8)for z in x),y["exterior"],y["signal"])
    archive(home,root,["bounds.csv","twins.csv"],"pack315_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
