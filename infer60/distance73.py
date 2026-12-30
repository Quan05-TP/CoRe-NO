"""Post-score instrument diagnostics. Never part of official rankings.

Probe a permanently hidden patch through training on other exterior
positions or through expressly privileged labelled examples. The latter
are counterfactual experiments about observability, not deployable methods.
No labels, predictors or hyperparameters are returned to the H73 pipeline.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from . import measure73 as m,score73 as s,book70 as b
from .registry import ar,table
from .report69 import archive
from reach53.budget import configure
from reach53.aperture import design,CORE,NAMES

GUIDED="9f3b2be1687c8e0bae053bde42037476170333cd5bdb44a0820a1390ea8cb04d"
GAPS=(14,4)
STEPS=(1,4)
REG=(.001,.03,.3,3.,30.)
LAYOUT=NAMES+("Short25","Long5","Delay5","Single75","Balanced15","Long25","Short75","DenseRing")
UNITS=("PastSame","OtherSites","SameSensor","Proxy","Scrambled")


def codes(g):
    # Ordered wall perimeter of a square. All positions outside the
    # central unobserved region. Keep the same nearest distance.
    radius=g+2
    perimeter=[]
    for k in range(radius*2-1):
        i=-radius+k
        perimeter.append((i,-radius))
    for turn in range(3):
        perimeter.extend([(-j-1,i)for i,j in perimeter[-(radius*2-1):]])
    perimeter=np.array(perimeter)
    assert len(np.unique(perimeter,axis=0))==len(perimeter)
    def stations(n):
        if n<=len(perimeter):return perimeter[np.arange(n)*len(perimeter)//n]
        other=[perimeter]
        index=1
        while sum(len(x)for x in other)<n:
            u=perimeter.copy()
            u=np.where(u<0,u-index,u+index)
            other.append(u)
            index+=1
        return np.vstack(other)[:n]
    def visits(n,ts):
        return np.array([(*xy,t)for t in ts for xy in stations(n)])
    layouts=[*design(g),visits(25,[-2,-1,0]),visits(5,range(-14,1)),
             visits(5,[-26,-22,-18,-14,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1,0]),
             visits(75,[0]),visits(15,range(-4,1)),visits(25,range(-14,1)),
             visits(75,[-2,-1,0]),visits(len(perimeter),range(-7,1))]
    assert len(layouts)==len(LAYOUT)
    for v in layouts:
        assert np.max(np.abs(v[:,:2]+.5),axis=1).min()>=g+1.5
        assert len(set(map(tuple,v)))==len(v)
    return dict(zip(LAYOUT,layouts))


def centered(z):return z-z.mean(-1,True)


def rms(z):return z.square().mean(-1).sqrt()


def extract(x,addresses,xy,times):
    i,j,t=torch.as_tensor(addresses,device=x.device).T
    return x[t+times[:,None],i+xy[0],j+xy[1]]


def fit(x,y,q):
    # Per-fold normalization and ridge. The same sensor units are used
    # across the entire fold. No normalization fitted on test labels.
    scale=x.square().mean().clamp_min(1.e-42).sqrt()
    x=x/scale
    q=q/scale
    gram=x.T@x/len(x)
    cross=x.T@y/len(x)
    ridge=torch.as_tensor(REG,device=x.device,dtype=x.dtype)
    eye=torch.eye(gram.size(0),device=x.device,dtype=x.dtype)
    coeff=torch.linalg.solve(gram+eye*ridge[:,None,None],cross[None])
    return q@coeff


def diagnostic(layout,z,g,k,stride,book,mode):
    # Four temporal quarters, 9 sites, each query before the next quarter.
    chunk=len(z)//4
    core=np.array([(*q,t)for t in (-1,0)for q in CORE])
    series=[]
    centers=m.centers(*z.shape[1:])
    shifts=[(0,0),(40,0),(-40,0),(0,40),(0,-40)]
    for di,dj in shifts[1:]:
        support=np.vstack((layout,core))[:,:2]+[di,dj]
        assert np.max(np.abs(support+.5),axis=1).min()>=g+1.5
    for quarter in range(4):
        x=z[quarter*chunk:(quarter+1)*chunk:stride]
        q=torch.arange(28,len(x),8,device=x.device)
        series0=[]
        for u,v in centers:
            items=[]
            for di,dj in shifts:
                spot=u+di,v+dj
                raw=extract(x,layout,spot,q).double()
                y=extract(x,core,spot,q).double()
                y=centered(y[:,16:]-y[:,:16])
                items.append(torch.cat((raw,y),1))
            series0.append(torch.stack(items,0))
        series.append(torch.stack(series0,0))
    a=torch.stack(series,0)
    # This test uses only quarters 2 through 4 as held-out records.
    n=a.size(-2)
    assert n==len(book["windows"])and len(book["locations"])==36
    if mode=="Contrast":
        pairs=[]
        index={tuple(x):i for i,x in enumerate(layout)}
        for i,(u,v,t)in enumerate(layout):
            if (u,v,t-1)in index:pairs.append((i,index[u,v,t-1]))
        if not pairs:return []
        i,j=np.asarray(pairs).T
        w=centered(a[...,i]-a[...,j])
    else:w=centered(a[...,:-16])
    b=a[...,-16:]
    num=torch.zeros((len(UNITS),len(REG)),device=z.device,dtype=torch.double)
    den=torch.zeros((),device=z.device,dtype=torch.double)
    for l in range(1,4):
        for h in range(9):
            p=w[l,h,0]
            t=b[l,h,0]
            den+=rms(t).sum()
            ids=[j for j in range(9)if j!=h]
            assert all(max(abs(centers[h][v]-centers[j][v])for v in range(2))>=64 for j in ids)
            # Every row in SameSensor is withheld by a contiguous time
            # split with a guard of >= 32 sampled ticks on each side.
            def other(q):
                return q[l,ids,0].flatten(0,1)
            def before(q):
                return q[:l,h,0].flatten(0,1)
            def offset(q):
                return q[:l,h,1:].flatten(0,2)
            estimates=[fit(before(w),before(b),p),fit(other(w),other(b),p)]
            cross=[]
            for idx in torch.arange(n,device=z.device).chunk(2):
                outside=(idx[:,None]-torch.arange(n,device=z.device)).abs().amin(0)>=4
                assert outside.any()
                cross.append(fit(p[outside],t[outside],p[idx]))
            estimates.extend([torch.cat(cross,1),fit(offset(w),offset(b),p),
                              fit(other(w),other(b).roll(1,0),p)])
            assert len(estimates)==len(UNITS)
            errors=rms(torch.stack(estimates)-t)
            num+=errors.sum(-1)
    res=(num/den).cpu().numpy()
    return [dict(gap=g,stride=stride,layout=k,measurements=len(layout),basis=mode,target=method,
                 dimensions=w.size(-1),queries=27*n,penalty=reg,center=value)
            for method,row in zip(UNITS,res)for reg,value in zip(REG,row)]


@torch.no_grad()
def run(home,i,job):
    configure()
    book,_,_=s.packs(home,"Guided",GUIDED)
    assert 0<=i<8
    g=GAPS[i//4]
    stride=STEPS[(i//2)%2]
    mode=("Level","Contrast")[i%2]
    f=home/"records73a"/"chirp.mat"
    assert ar.stamp(f)==book[m.tag("Guided",stride,g)]["hashes"][0]
    z=torch.as_tensor(m.read(f,"Guided"),device="cuda")
    out=[]
    for k,v in codes(g).items():
        rows=diagnostic(v,z,g,k,stride,book[m.tag("Guided",stride,g)],mode)
        out.extend(rows)
        print("complete",i,k,len(rows),flush=True)
    table(home/job/(str(i)+".csv"),out)
    print("end",i,flush=True)


def collect(home,job):
    from .report import read
    rows=[r for i in range(8)for r in read(home/job/(str(i)+".csv"))]
    for g in GAPS:
        for rate in STEPS:
            for a in UNITS:
                data=[r for r in rows if int(r["gap"])==g and int(r["stride"])==rate and r["target"]==a]
                def winner(w):
                    p=min(w,key=lambda r:float(r["center"]))
                    return p["layout"]+"/"+p["basis"]+"/"+p["penalty"]+"="+str(round(float(p["center"]),5))
                print(g,rate,a,winner([r for r in data if r["layout"]in NAMES]),
                      winner([r for r in data if int(r["measurements"])==75]),winner(data),flush=True)
    folder=home/job/"tables"
    table(folder/"diagnostic.csv",rows)
    archive(home,folder,["diagnostic.csv"],"layout73_")


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    if i=="collect":collect(Path(path),job)
    else:run(Path(path),int(i),job)
