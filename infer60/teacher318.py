"""H318. Synthetic paired training and evaluation sets for history baselines.

The stored release is never used for training. Randomize propagation
type, age, initial state, stepping rule, support and mass. Different
source seeds for train/validation/shift and all four replications.
"""
import sys,numpy as np,torch
from pathlib import Path
from . import local307 as p
from .registry import ar,table,save
from .report69 import archive
a=p.e.a
D=torch.float64
STAGE="teacher318a"
SEED=(7611,7633,7649,7681)
JOBS=tuple((k,s)for s in SEED for k in a.m.g.PANELS)
N=(32768,2048,2048)
SPLIT=("train","validation","shift")
PARTS=tuple((law,ic,mass) for law in (1,0)for ic in ("diagonal","square")for mass in (0,1))
# Four physics formulations paired on the same prior across both geometries.


def simulate(z,ic,law,first,n,gen,shift=False):
    dev=z["rate"].device
    rand=lambda *s:torch.rand(*s,device=dev,dtype=D,generator=gen)
    order=16 if ic=="diagonal"else 10
    ids=a.columns(ic,order,dev)
    m=torch.arange(1,25,device=dev,dtype=D)
    freq=torch.cat([(m[:12,None].square()+m[None,:12].square()).flatten().sqrt(),2.**.5*m])[ids]
    coeff=2.*rand(n,len(ids))-1.
    power=(.25+rand(n,1))if not shift else .04+rand(n,1)*.3
    coeff=coeff/freq[None]**power
    scale=(.002*(8.**rand(n))if law else .000020*(19.**rand(n)))
    r=scale[:,None,None]
    age=13+torch.randint(6,(n,),device=dev,generator=gen)
    init=coeff@z["initial"][:,ids].T
    v=coeff@z["coeff"][:,ids].T
    # All true times and scales stay outside any estimator's inputs.
    edge=(rand(n,1)<.35).double()
    v=v+edge*(coeff@z["edge"][:,ids].T)
    t=torch.arange(1.,18.,device=dev,dtype=D)[None].expand(n,-1)
    if shift:
        arg=scale[:,None]*(z["rate"].sqrt() if law else z["rate"])[None]
        if law:F=(8.*t[:,:,None]*(arg[:,None]/8.).atan()).cos()
        else:F=(-t[:,:,None]*4.*(arg[:,None]/4.).log1p()).exp()
    else:
        rule=("step5"if law else "step2")if first else "exact"
        F=p.evolve(z["rate"],scale,law,rule,t)
    path=(F*v[:,None])@z["projection"].T
    vol=torch.cat([init[:,None],init[:,None],path],1).float().double()
    idx=torch.arange(n,device=dev)
    x=torch.cat([vol[:,0,:36],vol[:,1:11,:388].flatten(1),vol[idx,age-2,388:397],
              vol[idx,age-1,388:421],vol[idx,age,388:421]],1)
    y=vol[idx,age,421:]-vol[idx,age-1,421:]
    if shift:
        eps=.0002*x.square().mean(1,True).sqrt()
        x+=eps*torch.randn(x.shape,device=dev,dtype=D,generator=gen)
        x[:,:36]=x[:,36:72]
    assert x.shape==(n,3991)and y.shape==(n,16)
    return x.float(),y.float()


@torch.no_grad()
def run(root,home,i):
    k,s=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    family=[a.load(home,k,j,p.e.SOURCE)for j in ("consistent","lumped","partial")]
    tic=a.m.tick()
    rows=[];files={}
    for j,(split,count)in enumerate(zip(SPLIT,N)):
        vals=[]
        g=torch.Generator(device="cuda").manual_seed(s+100000*(j+1))
        assert count%len(PARTS)==0
        m=count//len(PARTS)
        for law,ic,mass in PARTS:
            z=family[2 if j==2 else mass]
            for start in range(0,m,128):
                vals.append(simulate(z,ic,law,start<m*3//4,min(128,m-start),g,j==2))
        x,y=[torch.cat(field)for field in zip(*vals)]
        take=torch.randperm(count,device=x.device,generator=g)
        x=x[take];y=y[take]
        h=x[:,:3916]
        levels=h.square().mean(1).sqrt()
        y0=y-y.mean(1,True)
        rows.append(dict(panel=k,seed=s,split=split,examples=count,history=float(levels.median()),
               change=float((y.norm(dim=1)/levels).median()),shape=float((y0.norm(dim=1)/levels).median())))
        f=root/f"{i}_{split}.npz"
        files[split]=save(f,x=x.cpu().numpy(),y=y.cpu().numpy())
        print(k,s,split,count,round(a.m.tick()-tic,2),flush=True)
    ar.put(root/f"{i}.json",dict(panel=k,seed=s,seconds=a.m.tick()-tic,source=p.e.SOURCE,files=files,rows=rows))
    print("end",i,flush=True)


def seal(root,home):
    tags=[];tally=[];files={}
    for i,(k,s)in enumerate(JOBS):
        st=ar.get(root/f"{i}.json")
        assert st["source"]==p.e.SOURCE and (st["panel"],st["seed"])==(k,s)
        files[str(i)]=st["files"]
        for split in SPLIT:
            assert st["files"][split]==ar.stamp(root/f"{i}_{split}.npz")
        tags+=st["rows"]
        tally.append(dict(panel=k,seed=s,seconds=st["seconds"]))
    table(root/"scales.csv",tags)
    table(root/"cost.csv",tally)
    ar.put(root/"sealed.json",dict(files=files,source=p.e.SOURCE,sizes=N))
    print("locked",ar.stamp(root/"sealed.json"))
    print("elapsed",*[round(x["seconds"],2)for x in tally])
    archive(home,root,["scales.csv","cost.csv","sealed.json"],"pack318_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
