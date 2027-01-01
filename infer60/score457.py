"""Post-audit FD-DOT sensitivity. Primary units here are nonconstant supports."""
from pathlib import Path
import sys,torch,numpy as np
from . import judge432 as j,purge456 as c,recheck455 as audit,predict431 as p,fits429 as f,groups454 as g
from .registry import ar,save,table
from .report69 import archive
ROOT="score457a"
def read(home):
    src=home/c.ROOT/"sealed.json"
    doc=ar.get(src)
    assert ar.stamp(src)==(src.parent/"published.sha").read_text().strip()
    assert ar.stamp(home/p.ROOT/"sealed.json")==doc["original"]
    assert ar.stamp(home/g.ROOT/"sealed.json")==doc["exclusion"]["audit"]
    original=home/j.ROOT
    rec=ar.get(original/"source.json")["target"]
    path=original/rec["file"]
    assert ar.stamp(path)==rec["sha"]
    raw=np.load(path,allow_pickle=False)
    active=np.array([(np.abs(z-np.median(z.reshape(-1,2),axis=0)).max(-1)>1.e-5).any()for z in raw])
    target=j.d.target(torch.from_numpy(raw))
    loss=np.full((2,8,3,p.N,len(j.SCORES)),np.nan)
    for r in doc["records"]:
        name=f.label(r["method"],r["seed"],r["budget"])
        path=src.parent/(name+"_pred.npz")
        assert ar.stamp(path)==r["result"]
        with np.load(path,allow_pickle=False)as z:
            est,stat=[torch.from_numpy(z[k])for k in ("prediction","risk")]
        index=c.BUDGETS.index(r["budget"]),j.METHODS.index(r["method"]),c.SEEDS.index(r["seed"])
        assert np.isnan(loss[index]).all()
        loss[index]=j.evaluate(target,est,stat)[0]
        print("scored",name,round(loss[index][:,2].mean(),5),flush=True)
    assert np.isfinite(loss).all()
    return loss,active,ar.stamp(src)
def run(home):
    root=home/ROOT;root.mkdir(exist_ok=True)
    q=audit.read(home)
    loss,active,lock=read(home)
    assert len(set(q["shape"][~active]))==1 and not(set(q["shape"][active])&set(q["shape"][~active]))
    sha=save(root/"private.npz",loss=loss,active=active)
    rows=[];compare=[];paired=[];gates=[]
    all_=np.ones(p.N,bool)
    masks=[("active_support",active,q["shape"]),("official_scan",all_,np.arange(p.N)),
           ("official_volume",all_,q["test"]),("homogeneous_volume",~active,q["test"])]
    for label,keep,groups in masks:
        data=audit.reduce_groups(loss,groups,keep)
        avg=data.mean((2,3))
        n=data.shape[-2]
        prev=p.N
        try:
            p.N=n
            ci=j.bootstrap(data.transpose(0,4,1,2,3)[None],10000)[:,0]
        finally:p.N=prev
        for i,budget in enumerate(c.BUDGETS):
            base=dict(subset=label,budget=budget,scans=int(keep.sum()),groups=n)
            for k,key in enumerate(j.METHODS):rows.append(dict(**base,method=key,**dict(zip(j.SCORES,avg[i,k]))))
            for h,metric in enumerate(j.SCORES):
                score=avg[i,:,h]
                rival=score[1:].argmin()+1
                gap=score[rival]-score[0]
                dif=(data[i,rival,:,:,h]-data[i,0,:,:,h]).mean(1)
                lim,lo,hi=ci[:,i,h];wins=int((dif>0).sum())
                pct=100.*gap/max(score[rival],1.e-12)
                main=bool(label=="active_support"and h<2)
                if main:gates.append(bool(lim>0 and wins==3))
                compare.append(dict(**base,metric=metric,control=j.METHODS[rival],ours=score[0],best=score[rival],
                  gain=gap,pct=pct,lo95=lo,hi95=hi,lo4=lim,seed_wins=wins,rank=1+int((score<score[0]).sum()),main=int(main)))
                for m,seed in enumerate(c.SEEDS):
                    paired.append(dict(**base,metric=metric,control=j.METHODS[rival],seed=seed,ours=data[i,0,m,:,h].mean(),
                            best=data[i,rival,m,:,h].mean(),gain=dif[m]))
                if main or h==2:print(label,n,budget,metric,j.METHODS[rival],np.round([score[0],score[rival],pct,lo,hi],6),wins,flush=True)
    table(root/"scores.csv",rows)
    table(root/"contrasts.csv",compare)
    table(root/"paired.csv",paired)
    files=["scores.csv","contrasts.csv","paired.csv"]
    assert len(gates)==4
    ar.put(root/"sealed.json",dict(source=lock,private=sha,positive=gates,files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack457_")
if __name__=="__main__":run(Path(sys.argv[1]))
