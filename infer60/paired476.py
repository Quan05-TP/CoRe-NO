"""Post hoc matched-filter factorial and confirm the original pressure and seismic decisions."""
from pathlib import Path
import sys,numpy as np
from . import factor475 as a,depth473 as d,measure448 as b,ledger474 as c
from .registry import ar,save,table
from .report69 import archive
ROOT="paired476b"
SNIST="673425a46cae61d27f21c2d4690d6f21d59e02b9802acccf06efa3a04da8f1c6"
VESSEL="8dc79cc0cb663f29a0b8a5c25a62658be7ace075de76cfb4a787e03b20e8309d"
def read(home):
    src=home/a.ROOT
    sha=ar.stamp(src/"sealed.json")
    assert (src/"published.sha").read_text().strip()==sha
    m=ar.get(src/"sealed.json")
    assert ar.stamp(home/d.ROOT/"sealed.json")==SNIST
    real,groups,shared,counts=d.audit(home)
    assert counts==ar.get(home/d.ROOT/"sealed.json")["targets"]
    assert not shared.any() and counts["groups"]==len(real)
    assert m["previous"]==a.LOCK and m["records"]==[a.v.record(src,i,*job)for i in range(8)for job in a.jobs(i)]
    u=np.full((2,8,3,3,150,9),np.nan)
    for r in m["records"]:
        k,s,f=[r[v]for v in ("method","seed","budget")]
        p=src/(a.v.label(k,s,f)+".npz")
        with np.load(p,allow_pickle=False)as z:y=z["pred"].reshape(3,150,9)
        u[a.BUDGETS.index(f),a.METHODS.index(k),a.SEEDS.index(s)]=y
    assert np.isfinite(u).all()
    loss=np.square(u-real)
    return sha,loss,d.weights(groups)
def verify(home):
    # Independent aggregate point checks against published rankings.
    fields=[]
    for name,sha in ((b.ROOT,VESSEL),(d.ROOT,SNIST)):
        p=home/name
        assert ar.stamp(p/"sealed.json")==sha
        info=ar.get(p/"sealed.json")
        if name==b.ROOT:
            path=p/"private.npz"
            assert ar.stamp(path)==info["private"]
            with np.load(path,allow_pickle=False)as z:
                a0=z["loss"][...,0]
                for cohort in (np.ones(200,bool),z["clean"]):
                    for j in range(2):
                        value=a0[j][:,:,cohort].mean(2)
                        fields.append(dict(study="vessel",budget=b.f.BUDGETS[j],n=int(cohort.sum()),region="whole",
                             method=b.METHODS[0],rival=b.METHODS[1+int(value[1:].mean(1).argmin())],
                             wins=int((value[0]<value[1:].min(0)).sum()),worst=float((value[1:].min(0)-value[0]).min())))
        else:
            path=p/"errors.npz"
            assert ar.stamp(path)==info["private"]
            with np.load(path,allow_pickle=False)as z:
                a0=z["squared"]
                for j in range(2):
                    for start in (0,6):
                        value=np.sqrt(a0[j,...,start:].mean((2,3,4)))
                        fields.append(dict(study="snist",budget=d.v.BUDGETS[j],n=150,region="whole"if not start else "deep",
                             method=d.NAMES[0],rival=d.NAMES[1+int(np.square(value[1:]).mean(1).argmin())],
                             wins=int((value[0]<value[1:].min(0)).sum()),worst=float((value[1:].min(0)-value[0]).min())))
    return fields
def run(home):
    root=home/ROOT;root.mkdir(exist_ok=True)
    sha,loss,w=read(home)
    allrows=[];comp=[]
    for j,budget in enumerate(a.BUDGETS):
        for name,reg in (("whole",slice(None)),("deep",slice(6,9))):
            g=loss[j,...,reg]
            mse=g.mean((2,4))
            values=mse.mean(1)
            base=dict(budget=budget,region=name)
            for i,key in enumerate(a.METHODS):
                allrows.append(dict(**base,method=key,overall=d.rms(g[i]),**{f"noise{n}":d.rms(g[i,:,n])for n in range(3)}))
            reps=np.sqrt(w@values.T)
            for i,k in ((0,1),(0,2),(4,5),(4,6),(4,0)):
                lo0,lo,hi=np.quantile(reps[:,k]-reps[:,i],[.0025,.025,.975])
                m1,m2=d.rms(values[i]),d.rms(values[k])
                assert mse.shape==(len(a.METHODS),3,150)
                byseed=np.sqrt(mse.mean(axis=-1))
                wins=int((byseed[i]<byseed[k]).sum())
                assert 0<=wins<=3
                assert wins==sum(d.rms(g[i,r])<d.rms(g[k,r]) for r in range(3))
                row=dict(**base,model=a.METHODS[i],rival=a.METHODS[k],rmse=m1,reference=m2,pct=100*(m2-m1)/m2,
                         seed1=float(byseed[k,0]-byseed[i,0]),seed2=float(byseed[k,1]-byseed[i,1]),seed3=float(byseed[k,2]-byseed[i,2]),improvement=m2-m1,lo20=lo0,lo95=lo,hi95=hi,wins=wins,supported=int(lo0>0 and wins==3))
                comp.append(row)
                print(budget,name,i,k,np.round([m1,m2,row["pct"],lo0],3),wins,flush=True)
    assert len(comp)==20
    fields=verify(home)
    _,cost,times=c.summarize(home,a.ROOT)
    files=[]
    for k,rows in (("scores",allrows),("contrasts",comp),("independent_seed_rivals",fields),("cost",cost)):
        table(root/(k+".csv"),rows)
        files.append(k+".csv")
    ar.put(root/"sealed.json",dict(source=sha,files={k:ar.stamp(root/k)for k in files},prior=[VESSEL,SNIST],
        post_hoc=True,compute=times,supported=sum(u["supported"]for u in comp)))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack476_")
if __name__=="__main__":run(Path(sys.argv[1]))
