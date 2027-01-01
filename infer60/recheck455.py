"""FD-DOT sensitivity to repeated targets, scan multiplicity and unseen support."""
from pathlib import Path
import sys,numpy as np
from . import judge432 as j,predict431 as p,fits429 as f,groups454 as a
from .registry import ar,table
from .report69 import archive
ROOT="recheck455a"
def read(home):
    d=home/a.ROOT
    q=ar.get(d/"sealed.json")
    assert ar.stamp(d/"private.npz")==q["sha"]
    with np.load(d/"private.npz",allow_pickle=False)as z:return {k:z[k]for k in z.files}
def full(home):
    out=np.full((3,2,8,3,p.N,len(j.SCORES)),np.nan)
    root=home/j.ROOT
    for i in range(8):
        r=ar.get(root/f"r{i}.json")
        path=root/f"out{i}.npz"
        assert ar.stamp(path)==r["sha"]
        with np.load(path,allow_pickle=False)as z:
            for ref,L in zip(r["refs"],z["loss"]):
                idx=(p.LAYOUTS.index(ref["layout"]),f.BUDGETS.index(ref["budget"]),j.METHODS.index(ref["method"]),f.SEEDS.index(ref["seed"]))
                out[idx]=L
    assert np.isfinite(out).all()
    return out
def reduce_groups(V,index,keep):
    ids,group,count=np.unique(index[keep],return_inverse=True,return_counts=True)
    before=V[...,keep,:].swapaxes(-1,-2)
    sums=np.zeros((len(ids),)+before.shape[:-1])
    np.add.at(sums,group,np.moveaxis(before,-1,0))
    return (np.moveaxis(sums,0,-1)/count).swapaxes(-1,-2)
def run(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    q=read(home);loss=full(home)
    masks={"all":np.ones(p.N,bool),"train_same":q["volume_train"],"train_distinct":~q["volume_train"],
            "unseen":q["novel"],"shape_unseen":~(q["geometry_train"]|q["geometry_val"])}
    rows=[];compare=[]
    for label,keep in masks.items():
        if not keep.any():continue
        data=reduce_groups(loss,q["test"],keep)
        original=data.mean((3,4))
        n=data.shape[-2]
        measures=data.transpose(0,1,5,2,3,4)[:,:,[0,1,2,5,8,10]]
        prev=p.N
        try:
            p.N=n
            ci=j.bootstrap(measures,10000)
        finally:p.N=prev
        for u,layout in enumerate(p.LAYOUTS):
            for b,budget in enumerate(f.BUDGETS):
                base=dict(subset=label,layout=layout,budget=budget,scans=int(keep.sum()),groups=n)
                for k,key in enumerate(j.METHODS):rows.append(dict(**base,method=key,**dict(zip(j.SCORES,original[u,b,k]))))
                for h,k in enumerate((0,1,2,5,8,10)):
                    avg=original[u,b,:,k]
                    other=avg[1:].argmin()+1
                    delta=avg[other]-avg[0]
                    g=data[u,b,other,:,:,k]-data[u,b,0,:,:,k]
                    lim,lo,hi=ci[:,u,b,h]
                    compare.append(dict(**base,metric=j.SCORES[k],primary=avg[0],best=avg[other],control=j.METHODS[other],
                        gain=delta,pct=100.*delta/avg[other],lo95=lo,hi95=hi,wins=int((g.mean(1)>0).sum())))
                    if u==0 and k==2:print(label,budget,n,j.METHODS[other],np.round([avg[0],avg[other],100.*delta/avg[other],lo,hi],6),flush=True)
    table(root/"scores.csv",rows)
    table(root/"contrasts.csv",compare)
    files=["scores.csv","contrasts.csv"]
    ar.put(root/"sealed.json",dict(predictions=ar.stamp(home/j.ROOT/"sealed.json"),audit=ar.stamp(home/a.ROOT/"sealed.json"),
        files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack455_")
if __name__=="__main__":run(Path(sys.argv[1]))
