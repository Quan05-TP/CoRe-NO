"""One opening of the official FD-DOT targets after H431 commitment. No refitting."""
from pathlib import Path
import sys,hashlib,time,numpy as np,torch
from torch.nn import functional as F
from . import optics408 as o,data413 as d,predict431 as p,risk424 as v,fits429 as f
from .registry import ar,table,save
from .report69 import archive
from .mesh303 import tick
ROOT="judge432a"
METHODS=f.net.METHODS
assert METHODS[0]==f.net.PRIMARY
SCORES=("mua","mus","mean","spatial_a","spatial_s","spatial","far_a","far_s","far","shallow","deep","constant_a","constant_s")
def manifest(home):
    path=home/p.ROOT/"sealed.json"
    lock=(path.parent/"published.sha").read_text().strip()
    assert len(lock)==64 and ar.stamp(path)==lock
    src=ar.get(path)
    assert src["training"]==ar.stamp(home/f.ROOT/"sealed.json")
    assert src["inputs"]["training"]==d.LOCK
    return lock,src
def stage(root,home):
    lock,src=manifest(home)
    q=home/o.ROOT/"sealed.json"
    assert ar.stamp(q)==d.LOCK
    z=o.setup(home)
    assert ar.get(q)["source"]==ar.stamp(z)
    rec=o.read(z,root,"test/Y")
    assert rec["shape"]==[p.N,25,25,12,2]
    fields=ar.get(q)
    factors=fields["factors"]
    def codes(r,dir):
        src=dir/r["file"]
        assert ar.stamp(src)==r["sha"]
        x=np.load(src,mmap_mode="r",allow_pickle=False)
        return [hashlib.sha256(t.tobytes()).digest()for t in x]
    test=codes(rec,root)
    t=set(test)
    audit=dict(test_unique=len(t))
    for split in ("train","val"):
        a=set(codes(fields["data"][split+"/Y"],q.parent))
        audit[split+"_shared"]=len(a&t)
        audit[split+"_touched"]=sum(k in a for k in test)
    ar.put(root/"source.json",dict(predictions=lock,target=rec,audit=audit,factors=factors))
    print("opened",lock,audit,flush=True)
def half(loss,score,k,dim):
    # Fractional mass at the quantile boundary so ties never depend on record order.
    cut=score.kthvalue(k,dim=dim,keepdim=True).values
    low=score<cut
    tied=score==cut
    share=(k-low.sum(dim=dim,keepdim=True))/tied.sum(dim=dim,keepdim=True).clamp_min(1)
    w=low.float()+share*tied
    return (w*loss).sum(dim=dim)/k
def evaluate(y,pred,risk):
    err=pred-y
    s=d.accuracy(pred,y)
    far=err[:,:,-10:].square().mean((1,2,3)).sqrt()
    constant=err.mean((1,2,3)).abs()
    vol=err.square().mean((1,2)).sqrt().mean(-1)
    z=torch.cat((s[:,:2],s[:,:2].mean(1,keepdim=True),s[:,2:],s[:,2:].mean(1,keepdim=True),far,
                 far.mean(1,keepdim=True),vol[:,:4].mean(1,keepdim=True),vol[:,-4:].mean(1,keepdim=True),constant),1)
    assert z.shape==(p.N,len(SCORES))
    e=v.regions(err.square().mean((3,4))).flatten(1)
    # Separate regions containing spatial variability from homogeneous background.
    spread=(y-y.mean((1,2,3),keepdim=True)).square().mean((3,4))
    contrast=v.regions(spread).flatten(1)
    rows=[]
    def demean(a):return a-a.mean(1,keepdim=True)
    u=demean(e)
    for j,name in enumerate(v.NAMES):
        r=risk[...,j]
        g=demean(r)
        den=g.norm(dim=1)*u.norm(dim=1)
        corr=torch.where(den>1.e-9,(u*g).sum(1)/den,0)
        half_err=half(e.flatten(),r.flatten(),e.numel()//2,0)
        retained=half(e,r,50,1).mean()
        # Top 50 spatial-deviation regions by true field, retrospective diagnosis only.
        ind=torch.topk(contrast,50,dim=1).indices
        re=e.gather(1,ind);rr=r.gather(1,ind)
        rows.append(dict(order=name,all=float(e.mean().sqrt()),half=float(half_err.sqrt()),within=float(corr.mean()),
            within_half=float(retained.sqrt()),variable=float(re.mean().sqrt()),variable_half=float(half(re,rr,25,1).mean().sqrt()),
            ratio=float(r.mean()/e.mean())if name=="risk"else""))
    return z.cpu().numpy(),rows
@torch.no_grad()
def run(root,home,i):
    start=tick()
    lock,src=manifest(home)
    a=ar.get(root/"source.json")
    assert a["predictions"]==lock
    path=root/a["target"]["file"]
    assert ar.stamp(path)==a["target"]["sha"]
    y=d.target(torch.from_numpy(np.load(path,allow_pickle=False)).cuda())
    torch.backends.cuda.matmul.allow_tf32=False
    data=[];rows=[];refs=[]
    for q in src["records"]:
        if q["slot"]!=i:continue
        name=f.label(q["method"],q["seed"],q["budget"])+"_"+q["layout"]
        p0=home/p.ROOT/(name+".npz")
        assert ar.stamp(p0)==q["sha"]
        with np.load(p0,allow_pickle=False)as z:
            pred,risk=[torch.from_numpy(z[k]).cuda()for k in ("prediction","risk")]
        loss,select=evaluate(y,pred,risk)
        refs.append({k:q[k]for k in ("method","seed","layout","budget")})
        rows.extend({**refs[-1],**item}for item in select)
        data.append(loss)
        print("score",name,round(loss[:,2].mean(),6),round(tick()-start,2),flush=True)
    assert len(data)==18
    sha=save(root/f"out{i}.npz",loss=np.stack(data))
    ar.put(root/f"r{i}.json",dict(sha=sha,diagnostics=rows,refs=refs))
    print("end",i,round(tick()-start,2),flush=True)
def bootstrap(loss,draws=10000):
    # loss: [layout, budget, metric, method, seed, scan]
    m=loss.mean(-2)
    diff=m[:,:,:,1:]-m[:,:,:,:1]
    dims=diff.shape[:-1]
    flat=diff.reshape(-1,p.N).T.copy()
    rng=np.random.default_rng(716231)
    values=[]
    for j in range(0,draws,200):
        ids=rng.integers(0,p.N,size=(min(200,draws-j),p.N))
        W=np.stack([np.bincount(x,minlength=p.N)for x in ids])
        z=(W@flat/p.N).reshape((-1,)+dims)
        values.append(z.min(-1))
    return np.quantile(np.concatenate(values),[.0125,.025,.975],axis=0)
def summary(root,home):
    lock,src=manifest(home)
    a=ar.get(root/"source.json")
    assert a["predictions"]==lock
    fac=a["factors"]
    loss=np.full((3,2,len(SCORES),8,3,p.N),np.nan)
    risk=[];items=[]
    for i in range(8):
        r=ar.get(root/f"r{i}.json")
        path=root/f"out{i}.npz"
        assert ar.stamp(path)==r["sha"]
        with np.load(path,allow_pickle=False)as z:raw=z["loss"]
        assert len(r["refs"])==len(raw)==18
        for info,value in zip(r["refs"],raw):
            key=info["method"]
            idx=(p.LAYOUTS.index(info["layout"]),f.BUDGETS.index(info["budget"]),slice(None),METHODS.index(key),f.SEEDS.index(info["seed"]))
            assert np.isnan(loss[idx]).all()
            loss[idx]=value.T
            items.append(dict(**info,**dict(zip(SCORES,value.mean(0,dtype=np.float64)))))
        risk.extend(r["diagnostics"])
    assert np.isfinite(loss).all()
    table(root/"seeds.csv",items)
    table(root/"risk.csv",risk)
    ci=bootstrap(loss)
    scores=[];comparisons=[];matched=[];passed=[]
    for u,layout in enumerate(p.LAYOUTS):
        for b,budget in enumerate(f.BUDGETS):
            base=dict(layout=layout,budget=budget)
            avg=loss[u,b].mean((-2,-1))
            for i,name in enumerate(METHODS):
                row=dict(**base,method=name,**dict(zip(SCORES,avg[:,i])))
                scores.append(dict(**row,absorption_mm=avg[0,i]*.045*fac["mua_range"],scattering_mm=avg[1,i]*.074*fac["mus_range"]))
            for h,metric in enumerate(SCORES):
                rival=avg[h,1:].argmin()+1
                anchor=avg[h,0];ref=avg[h,rival]
                gap=ref-anchor
                wins=0
                for k,seed in enumerate(f.SEEDS):
                    ours=loss[u,b,h,0,k].mean()
                    other=loss[u,b,h,rival,k].mean()
                    wins+=int(other>ours)
                    matched.append(dict(**base,metric=metric,seed=seed,method=METHODS[0],control=METHODS[rival],ours=ours,other=other,delta=other-ours))
                lower,lo,hi=ci[:,u,b,h]
                primary=u==0 and h<2
                if primary:passed.append(bool(lower>0 and wins==3))
                comparisons.append(dict(**base,metric=metric,primary=int(primary),control=METHODS[rival],ours=anchor,
                    best=ref,gain=gap,pct=100*gap/ref,lo95=lo,hi95=hi,lo4=lower,seed_wins=wins,rank=1+int((avg[h]<anchor).sum())))
                if h==2 or primary:print(layout,budget,metric,METHODS[rival],np.round([anchor,ref,100*gap/ref,lo,hi,lower],7),wins,flush=True)
    assert len(passed)==4
    print("pass",passed,all(passed),flush=True)
    table(root/"scores.csv",scores)
    table(root/"contrasts.csv",comparisons)
    table(root/"paired.csv",matched)
    files=["seeds.csv","risk.csv","scores.csv","contrasts.csv","paired.csv","source.json"]
    ar.put(root/"sealed.json",dict(predictions=lock,hashes={k:ar.stamp(root/k)for k in files},pass_all=all(passed)))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack432_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="stage":stage(root,home)
    elif job=="summary":summary(root,home)
    else:run(root,home,int(job))
