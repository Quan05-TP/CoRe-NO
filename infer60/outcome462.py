"""One table of all layouts. Use the H448 clusters and precommitted decisions."""
from pathlib import Path
import sys,numpy as np
from . import choose459 as f,select460 as s,action461 as a,measure448 as b,layout458 as d
from .registry import ar,save,table
from .report69 import archive
ROOT="outcome462a"
NAMES=(*f.METHODS,*s.CHEAP,*("constant%d"%k for k in range(d.K)))
def read(home):
    src=home/a.ROOT/"sealed.json"
    lock=ar.stamp(src)
    assert lock==(src.parent/"published.sha").read_text().strip()
    q=ar.get(home/s.ROOT/"sealed.json")
    assert a.lock(home)==ar.get(src)["decisions"]
    with np.load(home/s.ROOT/"private.npz",allow_pickle=False)as z:A=z["actions"]
    choices=np.full((2,2,len(NAMES),3,a.x.N),-1,dtype=np.int64)
    assert len(A)==len(q["rows"])==24+len(s.CHEAP)
    for r,p in zip(q["rows"],A):
        assert ar.sha(p.tobytes())==r["sha"]
        k=NAMES.index(r["method"])
        if r["budget"]=="fixed":choices[:,:,k]=p.T[:,None,None,:]
        else:choices[:,f.BUDGETS.index(r["budget"]),k,f.SEEDS.index(r["seed"])]=p.T
    for k in range(d.K):choices[:,:,len(f.METHODS)+len(s.CHEAP)+k]=k
    assert choices.min()>=0 and choices.max()<d.K
    out=np.full((d.K,a.x.N,128,128),np.nan,dtype=np.float32)
    for rec in ar.get(src)["records"]:
        act=rec["action"];p=src.parent/f"action{act}.npz"
        assert ar.stamp(p)==rec["sha"]
        with np.load(p,allow_pickle=False)as z:out[act]=z["pred"].reshape(a.x.N,128,128)
    assert np.isfinite(out).all()
    score=home/b.ROOT/"sealed.json"
    info=ar.get(score)
    assert ar.stamp(score.parent/"private.npz")==info["private"]
    with np.load(score.parent/"private.npz",allow_pickle=False)as z:clean=z["clean"];group=z["group"]
    y,_=b.targets(home)
    assert ar.sha(y.tobytes())==info["targets"]
    losses=np.stack([b.metrics(u,y)[:,:2]for u in out]).transpose(2,1,0)
    return lock,choices,losses,clean,group
def cell(actions,loss,weight,base):
    n=len(loss)
    values=loss[np.arange(n),actions]
    per=values.mean(-1)
    avg=per.mean(1)
    prop=np.eye(d.K)[actions[0]]
    mean_layout=loss.mean(0)
    perm=prop.mean(1)@mean_layout
    means=np.r_[avg,perm.mean()]
    names=(*NAMES,"permuted")
    k=1+means[1:].argmin()
    draw=weight@values.mean(1).T
    null=((weight@prop.mean(0))*(weight@loss)).sum(1)
    diff=np.minimum(draw[:,1:].min(1),null)-draw[:,0]
    lower,lo,hi=np.quantile(diff,[.00625,.025,.975])
    lead=means[k]-means[0]
    seed=(per[k] if k<len(NAMES)else perm)-per[0]
    win=int((seed>0).sum())
    ok=bool(base["groups"]>=25 and win==3 and lower>0 and perm.mean()>means[0])
    fixed=mean_layout.min()
    row=dict(**base,control=names[k],ours=means[0],best=means[k],gain=lead,pct=100.*lead/means[k],
        best_constant=fixed,constant_gain=100.*(fixed-means[0])/fixed,
        permuted=perm.mean(),permutation_gain=perm.mean()-means[0],null_lower=np.quantile(null-draw[:,0],.00625),
        oracle=loss.min(-1).mean(),lo95=lo,hi95=hi,lo8=lower,rank=1+int((means<means[0]).sum()),seed_wins=win,passed=int(ok))
    print(base["split"],base["region"],base["budget"],names[k],np.round([means[0],means[k],row["pct"],lower],7),win,ok,flush=True)
    rows=[dict(**base,policy=h,error=v)for h,v in zip(names,means)]
    freq=[]
    for u,h in enumerate(NAMES):
        for j,t in enumerate(f.SEEDS):
            counts=np.bincount(actions[u,j],minlength=16)
            freq.append(dict(**base,policy=h,seed=t,error=per[u,j],**{"k%d"%w:int(l)for w,l in enumerate(counts)}))
    return row,rows,freq
def run(home):
    root=home/ROOT;root.mkdir(exist_ok=True)
    lock,plans,loss,clean,group=read(home)
    results=[];summary=[];counts=[]
    rng=np.random.default_rng(147821)
    for tag,keep in (("official",np.ones(a.x.N,bool)),("screened",clean)):
        if not keep.any():continue
        w=b.cluster_weights(group[keep],rng)
        for k,region in enumerate(("whole","center")):
            for j,budget in enumerate(f.BUDGETS):
                base=dict(split=tag,region=region,budget=budget,n=int(keep.sum()),groups=len(set(group[keep])))
                rec,scores,dist=cell(plans[k,j][...,keep],loss[k,keep],w,base)
                results.append(rec);summary+=scores;counts+=dist
    table(root/"contrasts.csv",results);table(root/"scores.csv",summary);table(root/"counts.csv",counts)
    files=["contrasts.csv","scores.csv","counts.csv"]
    sha=save(root/"private.npz",loss=loss)
    ar.put(root/"sealed.json",dict(source=lock,targets=ar.stamp(home/b.ROOT/"sealed.json"),private=sha,
        passed=sum(r["passed"]for r in results),expected=8,files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack462_")
if __name__=="__main__":run(Path(sys.argv[1]))
