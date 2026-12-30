"""Post-score adaptive time-scale identification with a known form.

Retrospective design following continuous79. The failure condition is
the inability to beat zero on the most recent exterior window.
Try denser absolute grids and abstain if this condition persists.

Reset the time scale to a shared absolute bracket rather than giving a
list centered on its true value. Minimize held history only. Never
access a query or a target until the scale has been chosen. This remains
a privileged diagnostic with known anisotropy, order and coefficients.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import oracle79 as o, privileged79 as px, score79 as s, solve79 as sim, layout74 as l
from .registry import table,SLOTS
from .report import read
from .report69 import archive
from .inspect77 import norm,center
from reach53.budget import configure

from .select79 import holdout,SIGMA
BRACKETS=((.2,4.5),(.12,2.1))


def search(k,args,mask,modes,shape,j,haddr,h,hold,size):
    # The search only receives the unit time propagator and the bounds.
    # The endpoints and multiplicative shrink factor do not use the truth.
    def evaluate(value):
        temp=list(args)
        temp[-1]=temp[-1]*value
        phi,_=o.propagate(k,temp,mask,j)
        M=o.rows(haddr,phi,modes)
        M*=shape[j].repeat(2*len(phi))
        return float(holdout(M,h,hold))
    l0,r0=np.log(BRACKETS[k])
    grid=np.linspace(l0,r0,size)
    vals=[evaluate(np.exp(a))for a in grid]
    u=int(np.argmin(vals))
    left=grid[max(0,u-1)]
    right=grid[min(len(vals)-1,u+1)]
    coarse=np.exp(grid[u])
    # Search within one selected cell on either side. Record failures.
    from scipy.optimize import minimize_scalar
    best=minimize_scalar(lambda x:evaluate(np.exp(x)),method='bounded',bounds=(left,right),
                         options=dict(maxiter=22,xatol=1.e-6))
    if best.fun>=vals[u]:return coarse,coarse,vals[u],vals[u],len(vals)+best.nfev
    return np.exp(best.x),coarse,best.fun,vals[u],len(vals)+best.nfev


def fit(*args):
    x,c,a,b,n=search(*args,23)
    first=(x,c,a,b,n)
    if a>=1.:
        for size in (177,705):
            x2,c2,a2,b2,n2=search(*args,size)
            n+=n2
            if a2<a:x,a=x2,a2
            if a<1.:break
    return x,first[0],a,first[2],n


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
        h=get("history")
        args=list(sim.initial(i,k,dev))
        mask,modes,shape=o.harmonics(i,k,dev)
        # The simulator supplies true non-clock coefficients. Remove dt
        # before passing the propagator to the search.
        dt=torch.as_tensor(sim.INTERVAL[k],device=dev,dtype=torch.double).repeat_interleave(2).repeat(3)
        if k==0:args[-1]=args[-1]/dt[:,None,None]
        else:args[-1]=torch.ones_like(args[-1])
        # Remove initial states too, including the true phase realizations.
        args[0]=torch.zeros_like(args[0])
        if k==1:args[1]=torch.zeros_like(args[1])
        chosen=[fit(k,args,mask,modes,shape,j,haddr,h[j],hold)for j in range(18)]
        x,v=map(get,("pilot","extra"))
        selected=torch.stack([torch.as_tensor(s.tr.archive(home,b,"fixed",label,order)["action"])[i*18:(i+1)*18,:,0].long()
                            for b in SLOTS]).to(dev)
        measured=torch.cat((x[:,:,None,:].expand(-1,-1,3,-1),v),-1)
        results=[]
        for j,(fine,coarse,loss,loss0,count) in enumerate(chosen):
            predictions=[]
            for value in (fine,coarse):
                temp=list(args)
                temp[-1]=temp[-1]*float(value)
                phi,_=o.propagate(k,temp,mask,j)
                M=o.rows(addr,phi,modes)
                M*=shape[j].repeat(2*len(phi))
                H,B,Z=M.split((len(haddr),8*3*75,8*32))
                B=B.reshape(8,3,75,-1)
                Z=Z.reshape(8,32,-1)
                Z=Z[:,16:]-Z[:,:16]
                Z=Z-Z.mean(1,True)
                predictions.append(px.reconstruct(H,B,Z,h[j],measured[j],SIGMA,False)["wrong_clock"])
            results.append(predictions)
            print("complete",p,j,flush=True)
        y=get("answer")
        for j,(fine,coarse,loss,loss0,count) in enumerate(chosen):
            ref=center(y[j])
            target=float(norm(ref).sum())
            err=abs(float(fine)/float(dt[j])-1.)
            row=dict(record=p,slot=i,case=j,width=j//6,interval=j//2%3,dt=float(dt[j]),
                  found=fine,first=coarse,offset=err,first_offset=abs(float(coarse)/float(dt[j])-1.),
                  evaluations=count,loss=loss,loss_first=loss0,target=target)
            for name,z in zip(("cost","first_cost"),results[j]):
                u=norm(center(z)-ref[:,None])
                row[name]=float(u[torch.arange(8,device=u.device)[None,:],selected[:,j]].sum(1).mean())
            row["reject"]=target if loss>=1. else row["cost"]
            row["first_reject"]=target if loss0>=1. else row["first_cost"]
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
            arr=lambda k:np.array([float(r[k])for r in sub])
            err=arr("offset")
            total=arr("target").sum()
            row=dict(record=p,width=b,n=len(sub),median=np.median(err),q90=np.quantile(err,.9),
                   worst=np.max(err),accurate=int((err<.01).sum()),precise=int((err<.001).sum()),
                   error=arr("cost").sum()/total,first_error=arr("first_cost").sum()/total,
                   safe_error=arr("reject").sum()/total,first_safe=arr("first_reject").sum()/total,
                   flagged=int((arr("loss_first")>=1.).sum()),abstain=int((arr("loss")>=1.).sum()),
                   first_miss=int((arr("first_offset")>=.001).sum()),
                   evaluations=arr("evaluations").mean())
            assert np.all(arr("loss")<=arr("loss_first")+1.e-15)
            out.append(row)
            print(p,b,*[round(v,7)for v in list(row.values())[2:]])
    table(dest/"summary.csv",out)
    archive(home,dest,files+["summary.csv"],"adaptive79_")


if __name__=="__main__":
    job,slot,path,key=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(job),key)
    else:run(Path(path),int(slot),Path(job),key)
