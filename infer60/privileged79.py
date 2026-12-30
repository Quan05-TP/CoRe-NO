"""Post-score error under privileged dynamics, with history ablations.

This tests a changed information set on previously scored examples. The
only fits inside 'reconstruct' use the registered exterior observations.
Neither actual initial Fourier coefficients nor hidden outcomes enter it.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import oracle79 as o, score79 as s, solve79 as sim, layout74 as l
from .registry import table,SLOTS
from .report import read
from .report69 import archive
from .inspect77 import norm,center
from reach53.budget import configure


def update(cov,value,past,sigma,n):
    V=cov[...,:n,:n]
    W=cov[...,n:,:n]
    eye=torch.eye(n,device=V.device,dtype=V.dtype)
    L=torch.linalg.cholesky(V+sigma**2*eye)
    diff=value[...,:n]-past[...,:n]
    beta=torch.cholesky_solve(diff[...,None],L)
    return past[...,75:]+(W[...,-16:,:]@beta).squeeze(-1)


def reconstruct(H,B,Z,h,v,sigma,valid):
    A=torch.cat((B,Z[:,None].expand(-1,3,-1,-1)),2)
    x=A.flatten(0,2)
    g=H.T@H
    L=torch.linalg.cholesky(g+sigma**2*torch.eye(len(g),device=g.device,dtype=g.dtype))
    z=torch.cholesky_solve(H.T@h[:,None],L)
    mean=(A@z).squeeze(-1)
    p=torch.linalg.solve_triangular(L,x.T,upper=False).T.reshape_as(A)*sigma
    cov=p@p.transpose(-1,-2)
    full=update(cov,v,mean,sigma,75)
    pilot=update(cov,v,mean,sigma,27)
    assert (pilot-pilot[:,:1]).abs().max()<1.e-6
    if not valid:return {"wrong_clock":full}
    raw=A@A.transpose(-1,-2)
    current=update(raw,v,0.*mean,sigma,75)
    blind=update(raw,v,0.*mean,sigma,27)
    assert (blind-blind[:,:1]).abs().max()<1.e-6
    return dict(prior=mean[...,75:],history_pilot=pilot,history_paid=full,current=current,pilot=blind)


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
            f={x:{}for x in (.0001,.01)}
            for correct in (True,False):
                # Deliberate time-scale error, fixed before the first diagnostic.
                alt=list(args)
                if not correct:alt[-1]=alt[-1]*1.05
                phases,_=o.propagate(k,alt,mask,j)
                M=o.rows(addr,phases,modes)
                M*=shape[j].repeat(2*len(phases))
                H,B,Z=M.split((len(haddr),8*3*75,8*32))
                B=B.reshape(8,3,75,-1)
                Z=Z.reshape(8,32,-1)
                Z=Z[:,16:]-Z[:,:16]
                Z=Z-Z.mean(1,True)
                for sigma in f:f[sigma].update(reconstruct(H,B,Z,h[j],measured[j],sigma,correct))
            forecasts.append(f)
            print("complete",p,j,flush=True)
        # Compare the same 8 actions and trajectories at both regularizations.
        y=get("answer")
        for j,estimators in enumerate(forecasts):
            ref=center(y[j])
            den=float(norm(ref).sum())
            jj=torch.arange(8,device=dev)[None,:]
            for sigma,z in estimators.items():
                row=dict(slot=i,record=p,case=j,width=j//6,interval=j//2%3,sigma=sigma,target=den)
                for m,tensor in z.items():
                    delta=norm(ref[:,None]-center(tensor))
                    assert delta.isfinite().all()
                    row[m]=float(delta[jj,selected[:,j]].sum(1).mean())
                    if m=="history_paid":
                        row["best"]=float(delta.min(-1).values.sum())
                        row["uniform"]=float(delta.sum(0).mean())
                out.append(row)
    table(dest/f"unit{i}.csv",out)
    print("end",i,flush=True)


def collect(home,dest,key):
    s.card(home,"field",key)
    files=[f"unit{i}.csv"for i in SLOTS]
    data=[r for f in files for r in read(dest/f)]
    assert len(data)==576
    out=[]
    for p in sim.NAMES:
        for sigma in (.0001,.01):
            for b in (-1,0,1,2):
                sub=[r for r in data if r["record"]==p and float(r["sigma"])==sigma and
                     (b<0 or int(r["width"])==b)]
                assert len(sub)==(144 if b<0 else 48)
                tot=lambda k:sum(float(r[k])for r in sub)
                row=dict(record=p,width=b,sigma=sigma,n=len(sub))
                cols="pilot current prior history_pilot history_paid uniform best wrong_clock".split()
                for col in cols:row[col]=tot(col)/tot("target")
                out.append(row)
                print(p,sigma,b,*[round(row[k],6)for k in cols])
    table(dest/"error.csv",out)
    archive(home,dest,files+["error.csv"],"privileged79_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
