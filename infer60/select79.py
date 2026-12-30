"""Post-score, privileged family experiment. Blind time-scale list selection.

Use the true PDE family, other coefficients and spectrum. Only the time
scale is varied. No claim of blind new-equation discovery.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import oracle79 as o, privileged79 as px, score79 as s, solve79 as sim, layout74 as l
from .registry import table,SLOTS
from .report import read
from .report69 import archive
from .inspect77 import norm,center
from reach53.budget import configure

FACTORS=(.90,.95,.99,1.,1.01,1.05,1.10)
SIGMA=1.e-4


def holdout(H,h,mask):
    X=H[~mask]
    a=X.T@X
    eye=torch.eye(len(a),device=a.device,dtype=a.dtype)
    L=torch.linalg.cholesky(a+SIGMA**2*eye)
    mean=torch.cholesky_solve(X.T@h[~mask,None],L)
    pred=(H[mask]@mean).squeeze(-1)
    actual=h[mask]
    return norm(pred-actual)/norm(actual).clamp_min(1.e-35)


def pilot(H,B,h,v):
    G=H.T@H
    eye=torch.eye(len(G),device=G.device,dtype=G.dtype)
    L=torch.linalg.cholesky(G+SIGMA**2*eye)
    u=torch.cholesky_solve(H.T@h[:,None],L)
    pred=(B[:,0,:27]@u).squeeze(-1)
    return norm(pred-v[:,0,:27])/norm(v[:,0,:27]).clamp_min(1.e-35)


def choose(support,query,permitted):
    # No preference for a central index. The cost ignores the numerical
    # value of each candidate factor. Ties favor the first one given.
    total=torch.stack((support[:,None].expand_as(query),query,support[:,None]*query),0)
    return total.masked_fill(~permitted[None,:,None],torch.inf).argmin(1)


@torch.no_grad()
def run(home,i,dest,key):
    configure()
    book,order,committed=s.card(home,"field",key)
    out=[]
    g=14
    dev="cuda"
    haddr=l.past(g)[0]
    steps=np.arange(28,85,8)
    offsets=np.stack((0*steps,0*steps,steps),-1)
    addr=np.vstack((haddr,(l.array(g)[None]+offsets[:,None,None]).reshape(-1,3),
                    (l.TARGET[None]+offsets[:,None]).reshape(-1,3)))
    hold=torch.as_tensor(haddr[:,2]>=21,device=dev)
    assert int(hold.sum())==812
    for k,p in enumerate(sim.NAMES):
        label=s.db.label(p,1,g)
        def get(name):
            return torch.as_tensor(s.db.data(home,"field",book,p,1,g,name),device=dev)[i*18:(i+1)*18].double()
        h,x,v=map(get,("history","pilot","extra"))
        selected=torch.stack([torch.as_tensor(s.tr.archive(home,b,"fixed",label,order)["action"])[i*18:(i+1)*18,:,0].long()
                            for b in SLOTS]).to(dev)
        measured=torch.cat((x[:,:,None,:].expand(-1,-1,3,-1),v),-1)
        args=sim.initial(i,k,dev)
        mask,modes,shape=o.harmonics(i,k,dev)
        forecasts=[]
        for j in range(18):
            costs,query,solutions=[],[],[]
            for factor in FACTORS:
                alt=list(args)
                alt[-1]=alt[-1]*factor
                phases,_=o.propagate(k,alt,mask,j)
                M=o.rows(addr,phases,modes)
                M*=shape[j].repeat(2*len(phases))
                H,B,Z=M.split((len(haddr),8*3*75,8*32))
                B=B.reshape(8,3,75,-1)
                Z=Z.reshape(8,32,-1)
                Z=Z[:,16:]-Z[:,:16]
                Z=Z-Z.mean(1,True)
                costs.append(holdout(H,h[j],hold))
                query.append(pilot(H,B,h[j],measured[j]))
                solutions.append(px.reconstruct(H,B,Z,h[j],measured[j],SIGMA,False)["wrong_clock"])
            e,f,z=map(torch.stack,(costs,query,solutions))
            assert torch.isfinite(z).all()and torch.isfinite(e).all()and torch.isfinite(f).all()
            a=torch.as_tensor(FACTORS,device=dev,dtype=torch.double)
            ids=choose(e,f,a>0.)
            miss=choose(e,f,a!=1.)
            # Only held history and pilot margins are used for selection.
            forecasts.append((ids,miss,e,f,z))
            print("complete",p,j,flush=True)
        y=get("answer")
        for j,(ids,miss,e,f,z) in enumerate(forecasts):
            v=center(y[j])
            time=torch.arange(8,device=dev)
            ref=norm(v).sum()
            action=selected[:,j]
            def score(idx):
                pick=z[idx,time]
                err=norm(center(pick)-v[:,None])
                return float(err[time[None,:],action].sum(1).mean())
            row=dict(slot=i,record=p,case=j,width=j//6,interval=j//2%3,target=float(ref),
                     true=score(3),early=score(1),late=score(5),
                     hold_true=float(e[3]),hold_miss=float(e[a!=1.].min()),
                     pilot_true=float(f[3].mean()),pilot_miss=float(f[a!=1.].amin(0).mean()))
            for r,rule in enumerate(("past","now","both")):
                row[rule+"_exact"]=float((a[ids[r]]==1.).double().mean())
                row[rule+"_cost"]=score(ids[r])
                row[rule+"_excluded"]=score(miss[r])
                row[rule+"_time_bias"]=float((a[miss[r]]-1.).abs().mean())
            out.append(row)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest,key):
    s.card(home,"field",key)
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    assert len(data)==288
    out=[]
    for p in sim.NAMES:
        for b in (-1,0,1,2):
            sub=[r for r in data if r["record"]==p and (b<0 or int(r["width"])==b)]
            assert len(sub)==(144 if b<0 else 48)
            tot=lambda k:sum(float(r[k])for r in sub)
            row=dict(record=p,width=b,n=len(sub))
            for k in sub[0]:
                if k in ("slot","record","case","width","interval","target"):continue
                ratio=k.endswith(("_cost","_excluded"))or k in ("true","early","late")
                row[k]=tot(k)/(tot("target")if ratio else len(sub))
            out.append(row)
            cols="true early late past_exact now_exact both_exact past_cost now_cost both_cost both_excluded hold_true hold_miss".split()
            print(p,b,*[round(row[k],7)for k in cols])
    table(dest/"recovery.csv",out)
    archive(home,dest,files+["recovery.csv"],"select79_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
