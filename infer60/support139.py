"""One-sided lack-of-fit tests for observed Gaussian laws.

This diagnostic is independent of the public program. No query uses another
query. Single-observation thresholds do not control FDR across a whole survey.
"""
from pathlib import Path
import numpy as np,torch,sys,time,csv,collections
from . import value138 as z,orient138 as a
from .finite137 import get,centered,magnitude
from .registry import ar,table
from .report69 import archive

ALPHA=.05
N=2048
TESTS=("Aligned","Independent","Opposite","Wrong","OffGrid","White","Weak","Unseen")
RULES=("Rigid","Free","Veto","Screen","Open","Pool")


def laws(g,mode):
    if mode=="Wrong":return a.offsets(g,True),.42
    if mode=="OffGrid":return np.array([(16,10),(18,-11),(12,17),(9,-18)]if g==14 else
                                      [(1,4),(2,-5),(4,1),(5,-2)]),.42
    if mode=="Unseen":return np.array([(16,-13),(16,-9),(8,16),(11,18)]if g==14 else
                                     [(5,1),(4,-3),(1,5),(3,4)]),.49
    return a.offsets(g),(.0 if mode=="White"else .14 if mode=="Weak"else .42)


def draw(g,sites,i,mode):
    v,amp=laws(g,mode)
    x=np.r_[sites,a.f.l.CORE]
    E=get((a.key(x[:,None]-x[None])[None]==a.key(v)[:,None,None]).astype(float))
    C=torch.eye(len(x),device=E.device,dtype=torch.double)+torch.cat((E,-E),0)*amp
    C=torch.linalg.cholesky(C).transpose(1,2)
    gen=torch.Generator(device=E.device).manual_seed(1390201+1000*g+i+20*TESTS.index(mode))
    flag=torch.randint(8,(N,),generator=gen,device=C.device)
    h=flag.clone()
    if mode=="Independent":
        h=(h+4*torch.randint(2,(N,),generator=gen,device=C.device))%8
    if mode=="Opposite":h=(h+4)%8
    rnd=torch.randn(N,z.W+1,len(x),device=E.device,dtype=torch.double,generator=gen)
    obs=rnd.clone()
    for j in range(8):
        ih=h==j
        iq=flag==j
        obs[ih,:-1]=rnd[ih,:-1]@C[j]
        obs[iq,-1]=rnd[iq,-1]@C[j]
    return obs[:,:-1,:33],obs[:,-1,:33],centered(obs[:,-1,33:])


def infer(h,q,law):
    mat,inv,ld,energy,edges=law
    past,now,m=z.score(h,q,inv,ld,mat)
    spec=past+now
    flip=past.roll(4,1)+now
    free=torch.logaddexp(spec,flip)-np.log(2.)
    iid=-.5*(h.square().sum((1,2))+q.square().sum(1))
    # Compare to every null. Evidence is density of independent N(0,1)
    # divided by the highest observed null density at this request.
    same=spec.amax(1)
    null=torch.maximum(same,flip.amax(1))
    veto=(iid-same)>=-np.log(ALPHA)
    screen=(iid-null)>=-np.log(ALPHA)
    rigid=(spec.softmax(1)[:,:,None]*m).sum(1)
    both=(free.softmax(1)[:,:,None]*m).sum(1)
    def prior(loglike):return (loglike.logsumexp(1)-np.log(8)-iid).sigmoid()
    post=prior(free)
    # A pooled predictor allows a .1 chance of a query sign switch given
    # membership, plus .5 prior probability of an independent field.
    mixture=torch.logaddexp(spec+np.log(.9),flip+np.log(.1))
    mixed=(mixture.softmax(1)[:,:,None]*m).sum(1)
    ys=(rigid,both,rigid*(~veto)[:,None],both*(~screen)[:,None],
        both*post[:,None],mixed*prior(mixture)[:,None])
    return torch.stack(ys),veto.double(),screen.double(),post


@torch.no_grad()
def run(root,home,slot):
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    start=time.monotonic()
    rows=[]
    for g in (14,4):
        for name,sites in a.geometries(home,g,1):
            if name not in ("Joint0","Robust0","Dense","Complete"):continue
            law=z.family(sites,g)
            for mode in TESTS:
                h,q,y=draw(g,sites,slot,mode)
                yp,u,v,p=infer(h,q,law)
                r=31
                tiny=infer(h[:r],q[:r],law)[0]
                torch.testing.assert_close(yp[:,:r],tiny,atol=1.e-9,rtol=1.e-9)
                mag=magnitude(y)
                for rule,b in zip(RULES,yp):
                    delta=magnitude(y-b)
                    net=mag.square()-delta.square()
                    rows.append(dict(slot=slot,gap=g,layout=name.rstrip("0"),task=mode,rule=rule,
                        n=N,err=float(delta.sum()),mass=float(mag.sum()),gain=float(net.mean()),
                        veto=float(u.mean()),screen=float(v.mean()),posterior=float(p.mean())))
            print(g,name,len(rows),round(time.monotonic()-start,2),flush=True)
    table(root/f"slot{slot}.csv",rows)
    print("done",slot,flush=True)

def reduce(root,home):
    data=[]
    out=[]
    groups=collections.defaultdict(list)
    for i in range(8):
        with (root/f"slot{i}.csv").open()as f:
            rows=list(csv.DictReader(f))
        data.extend(rows)
        for r in rows:
            assert int(r["slot"])==i
            groups[tuple(r[k]for k in ("gap","layout","task","rule"))].append(r)
    assert len(groups)==8*len(TESTS)*len(RULES)
    for (gap,layout,mode,rule),rows in groups.items():
        assert len(rows)==8==len(set(r["slot"]for r in rows))
        def a(k):return np.array([float(r[k])for r in rows])
        err=a("err").sum()/a("mass").sum()
        se=(a("err")/a("mass")).std(ddof=1)/np.sqrt(8)
        out.append(dict(gap=gap,layout=layout,task=mode,rule=rule,n=N*8,error=err,se=se,
                        **{k:a(k).mean()for k in ("gain","veto","screen","posterior")}))
    for row in out:
        if row['layout']=="Joint"and row['rule']=="Free":
            vals=[r['error']for r in out if (r['gap'],r['layout'],r['task'])==(
                    row['gap'],row['layout'],row['task'])]
            print(row["gap"],row["task"],*[round(z,5)for z in (*vals,row["screen"],row["posterior"])])
    table(root/"summary.csv",out)
    table(root/"draws.csv",data)
    archive(home,root,["summary.csv","draws.csv"],"pack139_")


if __name__=="__main__":
    base,work,k=sys.argv[1:]
    if k=="summary":reduce(Path(base),Path(work))
    else:run(Path(base),Path(work),int(k))
