"""Open the held-out velocities only after the published prediction lock."""
import time,sys
from pathlib import Path
import numpy as np
from . import shot472 as v
from .registry import ar,table,save
from .report69 import archive
ROOT="depth473a"
NAMES=(*v.METHODS,*v.ANALYTIC)
def load(home):
    src=home/v.ROOT
    path=src/"sealed.json"
    seal=ar.stamp(path)
    assert (src/"published.sha").read_text().strip()==seal
    obj=ar.get(path)
    assert obj["source"]==v.e.LOCK and obj["primary"]==NAMES[0]
    assert obj["records"]==[v.record(src,i,*job)for i in range(8)for job in v.jobs(i)]
    assert ar.stamp(src/"kernels.npz")==obj["inputs"]["sha"]
    with np.load(src/"kernels.npz",allow_pickle=False)as f:base=f["pred"]
    assert base.shape==(5,450,9)
    store=np.full((2,len(NAMES),3,3,150,9),np.nan)
    probe={}
    for row in obj["records"]:
        k,seed,b=row["method"],row["seed"],row["budget"]
        ind=(v.BUDGETS.index(b),NAMES.index(k),v.SEEDS.index(seed))
        file=src/(v.label(k,seed,b)+".npz")
        with np.load(file,allow_pickle=False) as z:t=z["pred"].reshape(-1,3,150,9)
        assert np.isfinite(t).all() and t.min()>=0 and t.max()<=4000
        store[ind]=t[0]
        if len(t)>1:
            assert len(t)==len(v.PROBES)
            probe[ind]=t
    store[:,len(v.METHODS):]=base.reshape(1,5,1,3,150,9)
    assert np.isfinite(store).all()and len(probe)==24
    _,inputs=v.inputs(home)
    assert inputs==obj["inputs"]["source"]
    return store,probe,seal
def keys(y):return [ar.sha(u.tobytes()) for u in y]
def audit(home):
    d=v.e.db
    real=d.read(home,"test_velocities",True)
    train=d.read(home,"train_velocities")
    tx,xx=d.read(home,"train_amplitudes"),d.read(home,"test_amplitudes")
    k=keys(real)
    _,groups=np.unique(k,return_inverse=True)
    groups=groups.ravel()
    shared=np.isin(k,keys(train))|np.isin(keys(xx),keys(tx))
    f=ar.stamp(home/d.ROOT/"test_velocities.npy")
    assert real.shape==(150,9)
    return real.astype(float),groups,shared,dict(test=f,groups=int(groups.max()+1),exact=int(shared.sum()),
        label_matches=int(np.isin(k,keys(train)).sum()),input_matches=int(np.isin(keys(xx),keys(tx)).sum()),
        test_clean=len(set(keys(xx))))
def weights(group):
    n=int(group.max()+1)
    w=np.random.default_rng(101133).multinomial(n,np.full(n,1/n),size=20000)[:,group].astype(float)
    return w/w.sum(1,keepdims=True)
def rms(a):return float(np.sqrt(a.mean()))
def report(root,home):
    pred,probe,commit=load(home)
    y,group,shared,counts=audit(home)
    print("overlap",counts,flush=True)
    loss=(pred-y)**2
    secret=save(root/"errors.npz",squared=loss,cluster=group,matches=shared)
    w=weights(group)
    scores=[];contrast=[];paired=[];layers=[];stress=[];positive=[]
    for bi,b in enumerate(v.BUDGETS):
        for i,k in enumerate(NAMES):
            d=loss[bi,i]
            for j in range(9):
                layers.append(dict(budget=b,method=k,layer=j+1,all=rms(d[...,j]),
                       **{f"noise{l}":rms(d[:,l,:,j])for l in range(3)}))
        for name,reg in (("whole",slice(None)),("deep",slice(6,9)),("shallow",slice(0,3))):
            values=loss[bi,...,reg]
            for noise,j in (("pooled",slice(None)),("clean",slice(0,1)),("one",slice(1,2)),("two",slice(2,3))):
                base=dict(region=name,budget=b,noise=noise)
                z=values[:,:,j].mean((2,4))
                each=np.sqrt(z.mean(2))
                mse=z.mean(1)
                avg=np.sqrt(mse.mean(1))
                per=np.sqrt(np.maximum(0.,w@mse.T))
                diff=per[:,1:].min(1)-per[:,0]
                ctrl=1+int(avg[1:].argmin())
                delta=avg[ctrl]-avg[0]
                lim,lo,hi=np.quantile(diff,[.0125,.025,.975])
                wins=int((each[0]<each[ctrl]).sum())
                bestwins=int((each[0]<each[1:].min(0)).sum())
                main=int(name!="shallow"and noise=="pooled")
                for i,k in enumerate(NAMES):scores.append(dict(**base,method=k,rmse=avg[i],
                          rank=1+int((avg<avg[i]).sum())))
                contrast.append(dict(**base,main=main,control=NAMES[ctrl],ours=avg[0],best=avg[ctrl],
                        gain=delta,pct=100*delta/avg[ctrl],lo4=lim,lo95=lo,hi95=hi,seed_wins=wins,
                        best_wins=bestwins,rank=1+int((avg<avg[0]).sum())))
                for i,seed in enumerate(v.SEEDS):
                    best=each[1:,i].argmin()+1
                    paired.append(dict(**base,seed=seed,primary=each[0,i],rival=NAMES[ctrl],fixed=each[ctrl,i],
                                       strongest=NAMES[best],minimum=each[best,i]))
                if main:
                    print(b,name,NAMES[ctrl],np.round([avg[0],avg[ctrl],100*delta/avg[ctrl],lim,lo,hi],4),wins,bestwins)
                    positive.append(bool(lim>0 and wins==3))
            for k in (NAMES[0],"resnet","band","wiener"):
                q=np.stack([probe[bi,NAMES.index(k),i] for i in range(3)]).astype(float)
                val=(q[...,reg]-y[:,reg])**2
                for a,act in enumerate(v.PROBES):
                    stress.append(dict(budget=b,method=k,region=name,probe=act,
                       overall=rms(val[:,a]),gain=rms(val[:,0])-rms(val[:,a]),
                       **{f"noise{l}":rms(val[:,a,l])for l in range(3)}))
    files=[]
    for name,rows in zip(("scores","contrast","paired","layers","probes"),(scores,contrast,paired,layers,stress)):
        files.append(name+".csv")
        table(root/files[-1],rows)
    assert len(positive)==4
    ar.put(root/"sealed.json",dict(predictions=commit,targets=counts,passed=positive,private=secret,
        files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack473_")
if __name__=="__main__":
    home=Path(sys.argv[1])
    root=home/ROOT;root.mkdir(exist_ok=True)
    report(root,home)
