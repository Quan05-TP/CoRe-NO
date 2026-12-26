"""Rebuild development tables. No H36 or H38 trial inputs here."""
import csv,json
from pathlib import Path
from . import pilot,arch,cone,window,share,stream

EXTRA=("DynamicNoLevel","DynamicRateRef","DynamicSections")
NARROW=("Chart","Conv","Inward","Ports","PortsDirect","SymWide")
HEADS=("Cone","ConeFree","ConeDirect","ConeNoPhase","ConePrior","ConeNoScale")
RUNS=dict(screen=pilot.BASE+EXTRA+arch.PILOT,
          shared=NARROW+("March","Attention","DynamicNoLevel"),
          capped=NARROW+cone.PILOT,
          more=NARROW+HEADS+("March","TravelTrim")+window.PILOT)


def extend(bank,folder):
    return stream.extend(bank)


def run(args,folder,arm):
    change=dict(screen=None,shared=share.mix,capped=share.limited,more=extend)
    pilot.run(args,folder,models=RUNS[arm],folder=arm,modify=change[arm],extended=arm=="more")


def write(path,rows):
    with path.open("w",encoding="utf8",newline="")as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(folder,dest):
    rows=[]
    train=[]
    for arm,keys in RUNS.items():
        pins=set()
        assert len(keys)==len(set(keys))
        for key in keys:
            stem=folder/arm/(key+"_"+str(pilot.SEED))
            m=json.loads(stem.with_suffix(".json").read_bytes())
            assert m["model"]==key and m["seed"]==pilot.SEED
            assert m["limit"]==34. and m["fixed"]==8192
            pins.add(m["draw"])
            train.append(dict(arm=arm,model=key,seed=pilot.SEED,draw=m["draw"],
                       parameters=m["parameters"],gpu=m["gpu"],memory=m["peak"],
                       fixed=m["used"]["fixed"][1],timed=m["used"]["time"][0],
                       elapsed=m["used"]["time"][1]))
            with stem.with_suffix(".csv").open()as f:
                for z in csv.DictReader(f):
                    if z["panel"]in share.CLASSES[0]+share.CLASSES[1]+share.CLASSES[2]:
                        if arm in ("capped","shared"):continue
                    # Released labels and independent synthetic check strata.
                    if not z["panel"].startswith(pilot.KEYS+("Images","Torus")):continue
                    rows.append(dict(arm=arm,**{k:round(float(z[k]),8)if k in
                         ("skill","cosine","size","win","bestScale","bestSigned")else z[k]
                         for k in ("model","budget","panel","n","skill","cosine",
                                   "size","win","bestScale","bestSigned")}))
        assert len(pins)==1
    dest.mkdir(exist_ok=True)
    write(dest/"fits.csv",train)
    write(dest/"diagnostics.csv",rows)
    for f in ("paths.csv","action.csv"):
        with (folder/f).open()as h:raw=list(csv.DictReader(h))
        write(dest/f,raw)
    print(len(train),len(rows))


def decisions(args,d38):
    import numpy as np
    from . import pilot,admissible as A,witness as W
    import torch,csv
    torch.set_num_threads(1)
    x,Y,k=pilot.data_for_tests(args,d38/"development.npz",extended=True)
    y=Y[:,pilot.data.I.CORE].astype(float)
    # Split the synthetic CHECKS into disjoint blocks. Calibration here
    # is a development approximation. Actual Verify will use its own draws.
    ix=np.arange(len(x))
    tags,ixfirst=np.unique(k,return_index=True)
    is_sim=(ix>=12768)
    first=np.zeros(len(x),int)
    for a in ixfirst:first[k==k[a]]=a
    train=is_sim&(((ix-first)//80)%2==0)
    seq=np.r_[ix[train],ix[~train]]
    v=torch.as_tensor(x[seq],device='cuda',dtype=torch.double)
    n=int(train.sum())
    truth=torch.as_tensor(y[seq[:n]],device='cuda')
    bank=W.prepare(n=128,m=144,device='cuda')
    bench=W.predict(v,bank)
    print('witness',v.shape,n,flush=True)
    y,k=y[seq[n:]],k[seq[n:]]
    scores=[]
    names=('H31Devito','H31Overthrust','H31Mantle1','H31Mantle2','H28PIV','H30Cube','H29RollH','H29RollV','H31Wave-Gauss','Room','Pulse','CrossH','CrossV','Images','Torus')
    for item in ('Cone','Chart','ConeFree','Conv','Inward','ConePrior','Ports','TravelTrim','ConeNoScale','ConeNoPhase','March','ConeDirect','PortsDirect','SymWide'):
     p=np.load(d38/"more"/(item+"_3801011.npz"))["fixed"][seq]
     t=torch.as_tensor(p,device="cuda")
     r=A.predict(v,t,truth,bench,styles=('Safe','NoWitness','Average','Mild','Strict','NoBands','Positive'))
     for title,(pred,aux)in [('Native',(t[n:],None)),*r.items()]:
        z=pred.cpu().numpy()
        a=[]
        for name in names:
            c=np.char.startswith(k,name)
            d=pilot.measure(y[c],z[c],name)
            scores.append(dict(model=item,style=title,panel=name,**d))
            a.append(round(d['skill'],2))
        if title in ("Safe","Average","NoWitness"):print(item,title,*a,flush=True)
    write(d38/'action.csv',scores)


def exterior(args,d38):
    import numpy as np
    from . import paths as T,pilot as P
    import torch,time,csv
    torch.set_num_threads(1)
    T.check()
    x,Y,k=P.data_for_tests(args,d38/"development.npz",extended=True)
    keys=P.KEYS+("Images","Torus")
    n=time.time()
    banks=T.build("cpu",8192)
    t=torch.tensor(x,dtype=torch.double)
    y=Y[:,P.data.I.CORE].astype(float)
    ids=np.concatenate([np.flatnonzero(np.char.startswith(k,p))[::3]for p in keys])
    print("rows",len(ids),flush=True)
    t=t[ids];k=k[ids];y=y[ids]
    s=T.predict(t,banks,batch=64,keep=12,steps=6)
    rows=[]
    for name,b in zip(("Pulse","Drift"),s):
     a,v,c,q=[e.numpy()for e in b]
     for p in keys:
        m=np.char.startswith(k,p)
        for tag,pred in zip(("Fit","Frozen","Reverse"),(a,v,c)):
            z=P.measure(y[m],pred[m],p)
            rows.append(dict(kind=name,model=tag,panel=p,initial=q[m,0].mean(),final=q[m,1].mean(),**z))
        print(name,p,*[round(z['skill'],2)for z in rows[-3:]],*[round(z,3)for z in q[m].mean(0)[:2]],flush=True)
    write(d38/'paths.csv',rows)
