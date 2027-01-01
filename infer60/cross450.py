"""Evaluate the locked secondary timing crossover on the official layout."""
import sys,numpy as np,torch
from pathlib import Path
from .registry import ar,save,table
from .report69 import archive
from . import judge432 as j,swap449 as c,fits429 as f,predict431 as p
ROOT="cross450a"
def run(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    src=home/c.ROOT/"sealed.json"
    lock=ar.stamp(src)
    assert lock==(src.parent/"published.sha").read_text().strip()
    doc=ar.get(src)
    original=home/j.ROOT
    assert doc["original"]==ar.stamp(home/p.ROOT/"sealed.json")==ar.get(original/"sealed.json")["predictions"]
    rec=ar.get(original/"source.json")["target"]
    path=original/rec["file"]
    assert ar.stamp(path)==rec["sha"]
    target=j.d.target(torch.from_numpy(np.load(path,allow_pickle=False)))
    loss=np.full((2,len(j.SCORES),8,3,p.N),np.nan)
    rows=[]
    for slot in range(8):
        info=ar.get(original/f"r{slot}.json")
        u=original/f"out{slot}.npz"
        assert ar.stamp(u)==info["sha"]
        with np.load(u,allow_pickle=False)as z:v=z["loss"]
        for q,x in zip(info["refs"],v):
            if q["budget"]!="clock"or q["layout"]!="official":continue
            mi=j.METHODS.index(q["method"]);si=f.SEEDS.index(q["seed"])
            assert np.isnan(loss[slot//4,:,mi,si]).all()
            loss[slot//4,:,mi,si]=x.T
    for r in doc["records"]:
        name=f.label(r["method"],r["seed"],"clock")
        path=src.parent/(name+"_pred.npz")
        assert ar.stamp(path)==r["result"]
        with np.load(path,allow_pickle=False)as z:
            est,stat=[torch.from_numpy(z[k])for k in ("prediction","risk")]
        out,_=j.evaluate(target,est,stat)
        mi=j.METHODS.index(r["method"]);si=f.SEEDS.index(r["seed"])
        h=r["slot"]//4
        assert np.isnan(loss[h,:,mi,si]).all()
        loss[h,:,mi,si]=out.T
        steps=(r["steps"],r["previous"])if h==0 else (r["previous"],r["steps"])
        for host in range(2):
            rows.append(dict(node=host,method=r["method"],seed=r["seed"],steps=steps[host],
                **dict(zip(j.SCORES,loss[host,:,mi,si].mean(-1)))))
    assert np.isfinite(loss).all()
    table(root/"seeds.csv",rows)
    joint=np.concatenate([loss,loss.mean(0,keepdims=True)],0)[:,None]
    ci=j.bootstrap(joint)
    pairs=[];scores=[]
    for k,node in enumerate(("gpu05","gpu06","balanced")):
        avg=joint[k,0].mean((-2,-1))
        for mi,m in enumerate(j.METHODS):
            scores.append(dict(node=node,method=m,**dict(zip(j.SCORES,avg[:,mi]))))
        for h,name in enumerate(j.SCORES):
            rival=avg[h,1:].argmin()+1
            dif=(joint[k,0,h,rival]-joint[k,0,h,0]).mean(-1)
            gap=avg[h,rival]-avg[h,0]
            pct=100.*gap/avg[h,rival]
            lim,lo,hi=ci[:,k,0,h]
            wins=int((dif>0).sum())
            pairs.append(dict(node=node,metric=name,control=j.METHODS[rival],ours=avg[h,0],rival=avg[h,rival],gain=gap,
               pct=pct,lo95=lo,hi95=hi,lo4=lim,seed_wins=wins,rank=int((avg[h]<avg[h,0]).sum())+1))
            if h<3:print(node,name,j.METHODS[rival],np.round([avg[h,0],avg[h,rival],pct,lo,hi],6),wins,flush=True)
    table(root/"scores.csv",scores)
    table(root/"contrasts.csv",pairs)
    files=["seeds.csv","scores.csv","contrasts.csv"]
    ar.put(root/"sealed.json",dict(secondary=lock,original=ar.stamp(original/"sealed.json"),
          scores={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack450_")
if __name__=="__main__":run(Path(sys.argv[1]))
