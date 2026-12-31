"""Value of target-linked sensing, with calibrated, drifting and omitted cases."""
import sys,torch,time,numpy as np,csv,collections
from pathlib import Path
from . import orient138 as a
from .finite137 import get,centered,magnitude
from .registry import table,ar
from .report69 import archive

N=2048
W=20
NAMES=("Dense","Complete","Retain","Diagnose","Joint","Robust")
SCENARIOS=("Stable","Flip","Mixed","Absent")
RULES=("Known","Static","Shift","Query","Pooled","Zero")


def family(x,g,alt=False):
    K,edges=a.bank(g,x,alt)
    B=get(K[:,33:,:33])
    R=get(K[:,:33,:33])
    inv=torch.linalg.inv(R)
    mat=B@inv
    q=centered(mat.transpose(1,2))
    unit=(q*(R@q)).sum((1,2))/16
    assert q.shape==(8,33,16) and unit.min()>=-1.e-12
    return q,inv,torch.logdet(R),unit,edges


def score(h,q,inv,logdet,idx):
    # Exact log likelihood over exterior histories and query.
    mom=h.transpose(1,2)@h
    L=-.5*(mom.flatten(1)@inv.flatten(1).T+len(h[0])*logdet)
    J=-.5*(torch.einsum('ni,kij,nj->nk',q,inv,q)+logdet)
    mean=torch.einsum('ni,kio->nko',q,idx)
    return L,J,mean


def fields(x,g,i,mode,n):
    # Common fields over the union. Degree <=2 at each possible lag.
    alt=mode=="Absent"
    v=a.offsets(g,alt)
    delta=a.key(x[:,None]-x[None])
    E=get((delta[None]==a.key(v)[:,None,None]).astype(float))
    K=torch.eye(len(x),dtype=torch.double,device=E.device)+torch.cat((E,-E),0)*.42
    C=torch.linalg.cholesky(K).transpose(-1,-2)
    gen=torch.Generator(device=E.device).manual_seed(1380100+i+g*100+SCENARIOS.index(mode)*20)
    t=torch.randint(8,(n,),generator=gen,device=E.device)
    history=t.clone()
    if mode in ("Flip","Mixed"):
        flip=torch.rand(n,device=E.device,generator=gen)<(1. if mode=="Flip"else .5)
        history[flip]=(history[flip]+4)%8
    z=torch.randn((n,W+1,len(x)),device=E.device,dtype=torch.double,generator=gen)
    # Never allocate per-draw square factors.
    target=z.clone()
    for j in range(8):
        ix=t==j
        target[ix,-1]=z[ix,-1]@C[j]
        ix=history==j
        target[ix,:-1]=z[ix,:-1]@C[j]
    return t,target


def group(home,g,slot,mode,designs):
    x,code=np.unique(np.vstack([z for name,z in designs]+[a.f.l.CORE]),axis=0,return_inverse=True)
    code=code.reshape(-1)
    t,data=fields(x,g,slot,mode,N)
    truth=centered(data[:,-1,code[-16:]])
    truthscale=magnitude(truth)
    rows=[]
    for j,(name,sites)in enumerate(designs):
        w=data[:,:,code[33*j:33*(j+1)]]
        q=w[:,-1]
        qmat,inv,ld,unit,edge=family(sites,g)
        hist,now,mean=score(w[:,:W],q,inv,ld,qmat)
        if mode=="Absent":
            actual,_,_,energy,_=family(sites,g,True)
        else:
            actual,energy=qmat,unit
        known=torch.bmm(q[:,None,:],actual[t]).squeeze(1)
        # On sign change, a prior-independent sign model can still use
        # histories to infer direction, sharing evidence across signs.
        L=torch.logaddexp(hist,hist.roll(4,1))
        for rule in RULES:
            p=None
            if rule=="Known":y=known
            elif rule=="Zero":y=torch.zeros_like(known)
            else:
                if rule=="Static":logit=now+hist
                if rule=="Shift":logit=now+L
                if rule=="Query":logit=now
                if rule=="Pooled":
                    # 90% confidence in a common sign after seeing history.
                    logit=now+torch.logaddexp(hist+np.log(.9),hist.roll(4,1)+np.log(.1))
                p=logit.softmax(1)
                y=(p[:,:,None]*mean).sum(1)
            def sq(v):return v.square().mean(-1)
            err=magnitude(truth-y)
            net=sq(truth)-sq(truth-y)
            gain=sq(y)
            loss=sq(known-y)
            ambiguity=None if p is None else (p*sq(mean-y[:,None])).sum(1)
            match=rule=="Static"and mode=="Stable"or rule=="Shift"and mode=="Mixed"
            # Independently compare posterior ambiguity and Bayes risk.
            if match:
                eps=loss-ambiguity
                assert abs(eps.mean())<=10*eps.std()/np.sqrt(N)+1.e-10
            def avg(x):return float(x.mean())
            def hit(p):
                m=p.amax(1,keepdims=True)
                mask=p>=m-1.e-10
                return float((mask[torch.arange(len(t),device=t.device),t]/mask.double().sum(1)).mean())
            rows.append(dict(slot=slot,gap=g,task=mode,layout=name,rule=rule,n=N,
                mass=avg(truthscale),error=avg(err),square=avg(err.square()),
                available=avg(energy),remaining=avg(loss),gain=avg(net),
                projection=avg(gain),ambiguity=0. if p is None else avg(ambiguity),
                correct=0. if p is None else hit(p)))
    return rows


@torch.no_grad()
def run(root,home,slot):
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    rows=[]
    start=time.monotonic()
    for g in (14,4):
        # Two layouts are dual-purpose, two single-purpose and two
        # references. No optimization of a restart on a simulated label.
        grids=[(k.rstrip("0"),x)for k,x in a.geometries(home,g,1)]
        assert tuple(k for k,_ in grids)==NAMES
        for mode in SCENARIOS:
            rows.extend(group(home,g,slot,mode,grids))
            print(g,mode,len(rows),round(time.monotonic()-start,2),flush=True)
    table(root/f"slot{slot}.csv",rows)
    print("done",slot,flush=True)

def summary(root,home):
    rec=[]
    data=[]
    points=[]
    totals=collections.defaultdict(list)
    for i in range(8):
        with (root/f"slot{i}.csv").open()as h:
            for row in csv.DictReader(h):
                assert int(row['slot'])==i and int(row['n'])==N
                key=tuple(row[k]for k in ("gap","task","layout","rule"))
                totals[key].append(row)
                data.append(row)
    for g in (14,4):
        for k,sites in a.geometries(home,g,1):
            name=k.rstrip("0")
            for j,(x,y)in enumerate(sites):
                points.append(dict(gap=g,layout=name,id=j,x=x,y=y,pilot=int(j<9)))
    assert len(totals)==2*len(SCENARIOS)*len(NAMES)*len(RULES)
    for (g,t,name,rule),li in totals.items():
        assert len(li)==8==len({u["slot"]for u in li})
        def stat(k):return np.array([float(x[k])for x in li])
        cols={k:stat(k).mean()for k in ('square','available','remaining','gain','projection','ambiguity','correct')}
        pred=stat("error")/stat("mass")
        err=stat("error").sum()/stat("mass").sum()
        rec.append(dict(gap=g,task=t,layout=name,rule=rule,n=N*8,error=err,
                 se=pred.std(ddof=1)/np.sqrt(8),**cols))
        if (t=="Stable"and rule=="Static")or(name=="Joint"and rule in ("Static","Shift","Known")):
            print(g,t,name,rule,*[round(z,5)for z in (err,*[cols[k]for k in ("available","remaining","gain","ambiguity","correct")])])
    table(root/"draws.csv",data)
    table(root/"layouts.csv",points)
    table(root/"summary.csv",rec)
    archive(home,root,["summary.csv","draws.csv","layouts.csv"],"pack138_")


if __name__=="__main__":
    folder,cwd,slot=sys.argv[1:]
    if slot=="summary":summary(Path(folder),Path(cwd))
    else:run(Path(folder),Path(cwd),int(slot))
