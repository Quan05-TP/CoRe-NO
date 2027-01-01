"""H186. Separate post-seal checks. No training or candidate selection."""
import torch,numpy as np,sys,time
from pathlib import Path
from . import predict185 as z,score173 as s,report150 as r
from .registry import ar,table,save,SLOTS
from .report69 import archive
from .design80 import ctr
p=z.p
D=z.D
PRIMARY=z.PRIMARY
SEED=18518673
DRAWS=10000
JOBS=tuple((14,c,k)for c in D.CHAINS for k in s.s.STATS)
MECH=("Skip185","NoAdapt185","Prior185","Sign185","Narrow_WrongClock","Narrow_Diagonal")
MATCH=("Simple185","Constant185","Mean185","Reverse185","Cross185","NoAdapt185","Skip185",
       "Narrow_Base","Narrow_StepOnly","Narrow_Equal","Narrow_JointPhysical","Narrow_Current",
       "Wide_Base","Wide_StepOnly","Wide_Equal","Wide_JointPhysical","Wide_Current")
gpu=s.gpu


def locked(home,key):
    fname=home/z.STAGE/"sealed.json"
    assert ar.stamp(fname)==key
    d=ar.get(fname)
    assert d["method"]==PRIMARY and d["history"]==D.KEY and d["old"]==z.LOCK
    assert len(d["files"])==32 and tuple(d["new"])==z.NAMES
    older=z.frozen(home)
    names=older["prior"]+older["extra"]+d["new"]
    assert len(names)==len(set(names))==398+len(z.NAMES)
    return d,older,names


def truth(home,k):
    root=home/D.INPUT
    assert ar.stamp(root/"inventory.json")==D.KEY
    tag=ar.get(root/"inventory.json")[k]
    path=root/"metadata"/(k+".json")
    assert ar.stamp(path)==tag["record"]
    data=ar.get(path)
    expected=data["meta"]["14"]["answer"]
    y=ar.load(root/"answer"/f"{k}14.npz",expected)["z"]
    assert y.shape==(600,2,16) and y.dtype==np.float64 and np.isfinite(y).all()
    return y,data["runs"]


def new(home,doc,k):
    parts=[]
    for i in range(8):
        f=z.file(home/z.STAGE,i,k)
        item,meta=s.checked(f,doc["files"][f.name])
        assert meta["lock"]==z.LOCK and meta["slot"]==i and meta["panel"]==k
        assert tuple(meta["methods"])==z.NAMES and tuple(meta["diagnostic"])==z.n.INFO
        parts.append(item)
    def get(key):return np.stack([a[key]for a in parts],axis=1).reshape(600,*parts[0][key].shape[1:])
    x,t,u,g=[get(key)for key in ("pred","t","u","weight")]
    a,b=torch.as_tensor(x[:,:,len(z.EXTRA):]).chunk(2,2)
    out,w=z.combine(a,torch.as_tensor(t),b,torch.as_tensor(u))
    np.testing.assert_allclose(out.numpy(),x,rtol=1.e-11,atol=2.e-12)
    np.testing.assert_allclose(w.numpy(),g,rtol=1.e-11,atol=1.e-12)
    return x,t,u,g


def prior(home,older,k,clk,i):
    ctrl=p.read(home,p.frozen(home),k,14,clk,i)
    f=p.f.out(home/p.STAGE,k,14,clk,i)
    v,meta=s.checked(f,older["predictions"][f.name])
    tag=older["laws"][p.shared(home/p.STAGE,k,14).name]["sha"]
    assert meta["identity"]==p.identity(i,k,14,clk,tag) and tuple(meta["names"])==p.NEW
    return np.concatenate([ctrl["pred"],v["pred"]],2),ctrl["level"]


@torch.no_grad()
def score(root,home,key,index):
    doc,older,names=locked(home,key)
    k=D.PARTS[index%4]
    clk=D.CHAINS[index//4]
    x,t,u,g=new(home,doc,k)
    y,runs=truth(home,k)
    assert [v["file"]for v in runs]==[0]*200+[1]*200+[2]*200
    vals=[]
    checks=[]
    base=None
    for i in SLOTS:
        first,level=prior(home,older,k,clk,i)
        pred=np.concatenate([first,x],2)
        assert np.isfinite(pred).all()and pred.shape==(600,2,len(names),16)
        num,den,err=s.s.compute(pred,y,level)
        if base is None:base=den
        np.testing.assert_array_equal(den,base)
        assert den.sum(1).min()>0.
        vals.append(num)
        checks.append(dict(panel=k,clock=clk,slot=i,residual=err,methods=len(names)))
    cube=np.stack(vals)
    token=root/f"score{index}.npz"
    sha=save(token,cube=cube,base=base)
    ar.put(token.with_suffix(".json"),dict(key=key,sha=sha,panel=k,clock=clk))
    masks=[("all",np.ones(len(runs),bool)),("test",np.array([v["split"]=="test"for v in runs]))]
    masks.extend((runs[j]["regime"],np.array([v["file"]==i for v in runs]))for i,j in enumerate((0,200,400)))
    parts=[]
    support=[]
    for label,mask in masks:
        assert mask.sum()>0 and base[0,mask].sum()>0.
        v=cube[:,0][:,mask].sum(1).mean(0)/base[0,mask].sum()
        c=names.index(PRIMARY)
        other=v.copy()
        other[c]=np.inf
        same=np.array([names.index(y0)for y0 in MATCH])
        parts.append(dict(panel=k,clock=clk,subset=label,n=mask.sum(),method=v[c],
            rank=1+int((v<v[c]).sum()),best_old=names[v[:398].argmin()],old_score=v[:398].min(),
            best_same=names[same[v[same].argmin()]],same_score=v[same].min(),
            best_all=names[other.argmin()],all_score=other.min(),base=v[names.index("Skip185")],
            narrow=v[names.index("Narrow_Response")],wide=v[names.index("Wide_Response")],
            fixed=v[names.index("NoAdapt185")],mean=v[names.index("Mean185")]))
        target=s.s.center(y)[mask]
        a=s.s.norms(x[mask,:,0]-target)
        b=s.s.norms(x[mask,:,z.NAMES.index("Skip185")]-target)
        for name,j0 in (("narrow",t),("wide",u)):
            z0=j0[mask]
            support.append(dict(panel=k,clock=clk,subset=label,solver=name,n=mask.sum(),
                match=int((z0[...,0]==D.PARTS.index(k)).sum()),hits=int((z0[...,5]==[13,14]).sum()),
                weight=g[mask].mean(),higher=int((g[mask]>.5).sum()),better=int((a<b).sum()),
                worse=int((a>b).sum()),control=float(b.sum()/s.s.norms(target).sum()),
                **{name0:np.median(z0[...,i])for i,name0 in enumerate(z.n.INFO)}))
    for label,rows in (("checks",checks),("parts",parts),("support",support)):
        table(root/f"{label}{index}.csv",rows)
    ar.put(root/f"ok{index}.json",dict(key=key,panel=k))
    print(k,clk,parts[0],flush=True)


def boot(root,key,index,names):
    g,clk,metric=JOBS[index]
    seed=np.random.default_rng(SEED)
    def weights(n):return seed.multinomial(n,np.full(n,1./n),size=DRAWS)
    trained=gpu(weights(8)).double()/8.0
    tensors=[]
    slots=[]
    for j,k in enumerate(D.PARTS):
        count=gpu(np.concatenate([weights(n)for n in (200,200,200)],1)).double()
        token=root/f"score{j+4*D.CHAINS.index(clk)}.npz"
        d=ar.get(token.with_suffix(".json"))
        assert d["key"]==key and d["panel"]==k and d["clock"]==clk
        data=ar.load(token,d["sha"])
        m0=s.s.STATS.index(metric)
        z=gpu(data["cube"][:,m0])
        den=gpu(data["base"][m0])
        point=z.sum(1)/den.sum()
        slots.append(point)
        panel=[point.mean(0,keepdim=True)]
        for q,sample in enumerate(count.split(500)):
            mass=sample@den
            values=sample@z.transpose(0,1).flatten(1)
            w=trained[q*500:q*500+len(mass)]
            sums=torch.bmm(w[:,None],values.view(len(mass),8,len(names)))[:,0]
            ratio=sums/torch.where(mass>0,mass,float("nan"))[:,None]
            if q==0:
                manual=(z*sample[0][None,:,None]*w[0,:,None,None]).sum((0,1))/mass[0]
                torch.testing.assert_close(ratio[0],manual,rtol=1.e-10,atol=1.e-12,equal_nan=True)
            panel.append(ratio)
        tensors.append(torch.cat(panel))
    a=torch.stack(tensors,1)
    inc=a.isfinite().flatten(1).all(1)
    assert inc[0] and inc.sum()>1
    a=a[inc]
    macro=a.mean(1)
    ident=names.index(PRIMARY)
    def methods(seq):
        ids=[names.index(k) for k in seq if k!=PRIMARY]
        assert len(ids)==len(set(ids))>0
        return torch.tensor(ids,device=a.device)
    roster={"all":methods(names),"earlier":methods(names[:398]),"matched":methods(MATCH),
            "same":methods(names[398:]),"classic":methods(names[:341]),
            "with_clock":methods([v for v in names if v.startswith("Same_")])}
    tag=dict(gap=g,clock=clk,metric=metric)
    summary=[]
    idxs=tuple(dict.fromkeys((*MECH,*MATCH,"Narrow_Response","Wide_Response","Narrow_LocalScore",
        "Wide_LocalScore","Narrow_SmoothPrior","Wide_SmoothPrior","Narrow_CvRisk","Wide_CvRisk",
        "H168_Restore168","Legacy_AKR","Legacy_Trace","Legacy_H53","Current_BlendTest117","Kernel_LocalAxis")))
    def margin(label,axis,method,c,ours,tail):
        diff=(c-ours).cpu().numpy()
        lo,hi=np.quantile(diff[1:],[tail,1.-tail])
        summary.append(dict(**tag,group=label,panel=axis,best=method,error=float(ours[0]),other=float(c[0]),
             margin=diff[0],lo=lo,hi=hi,tail=tail,undefined=int((~inc).sum()),positive=(diff[1:]>0.).mean()))
    for family,ids in roster.items():
        low,which=a.index_select(2,ids).min(2)
        common,common_i=macro.index_select(1,ids).min(1)
        margin(family,"Common",names[int(ids[common_i[0]])],common,macro[:,ident],.025)
        margin(family,"Separate","variable",low.mean(1),macro[:,ident],.025)
        for j,k in enumerate(D.PARTS):
            margin(family,k,names[int(ids[which[0,j]])],low[:,j],a[:,j,ident],.025/4)
    for k in idxs:
        i=names.index(k)
        margin("single","Common",k,macro[:,i],macro[:,ident],.025/6 if k in MECH else .025)
    table(root/f"margin{index}.csv",summary)
    points=[]
    v=torch.stack(slots,1)
    for k,arr in zip((*D.PARTS,"Common"),(*v.unbind(1),v.mean(1))):
        a0=arr.mean(0).cpu().numpy()
        spread=arr.std(0).cpu().numpy()
        for i,method in enumerate(names):
            points.append(dict(**tag,panel=k,method=method,error=a0[i],slot_sd=spread[i],
                               rank=1+int((a0<a0[i]).sum())))
    table(root/f"scores{index}.csv",points)
    print("bootstrap",index,tag,summary[0],flush=True)


def report(root,home,key):
    doc,older,names=locked(home,key)
    rows={}
    files=[]
    for tag in ("parts","support","checks","scores","margin"):
        n=len(JOBS)if tag in ("scores","margin")else len(SLOTS)
        entries=[v for j in range(n)for v in r.read(root/f"{tag}{j}.csv")]
        rows[tag]=entries
        table(root/(tag+".csv"),entries)
        files.append(tag+".csv")
    assert len(rows["checks"])==64 and len(rows["scores"])==len(names)*5*4
    assert len(rows["parts"])==40 and len(rows["support"])==80
    discrepancy=max(float(v["residual"])for v in rows["checks"])
    assert discrepancy<2.e-11
    summary=[]
    for clk in D.CHAINS:
        for subset,n in (("all",2400),("test",345),("low",800),("medium",800),("high",800)):
            block=[v for v in rows["parts"]if v["clock"]==clk and v["subset"]==subset]
            assert len(block)==4 and set(v["panel"]for v in block)==set(D.PARTS)
            assert sum(int(v["n"])for v in block)==n
            summary.append(dict(clock=clk,subset=subset,n=n,**{t:np.mean([float(v[t])for v in block])
                for t in ("method","old_score","same_score","all_score","base","narrow","wide","fixed","mean")}))
    table(root/"split_means.csv",summary)
    focus=[v for v in rows["margin"]if v["clock"]=="time"and v["metric"]=="shape"and v["gap"]=="14"]
    table(root/"primary.csv",focus)
    def passed(v):return float(v["lo"])>0. and int(v["undefined"])==0
    def assess(group):
        pool=[v for v in focus if v["group"]==group]
        assert [v["panel"]for v in pool]==["Common","Separate",*D.PARTS]
        return dict(wins=[v["panel"]for v in pool[2:]if passed(v)],
            positive=[v["panel"]for v in pool[2:]if float(v["margin"])>0.],
            common=passed(pool[0]),separate=passed(pool[1]),complete=all(map(passed,pool)))
    results={k:assess(k)for k in ("all","earlier","matched","same","classic","with_clock")}
    mech=[v for v in focus if v["group"]=="single" and v["best"]in MECH]
    assert len(mech)==6
    verdict=dict(seal=key,models=len(names),panels=D.PARTS,primary=PRIMARY,success=results["all"]["complete"],
        mechanism=all(map(passed,mech)),effects=results,max_discrepancy=discrepancy,
        undefined_max=max(int(v["undefined"])for v in rows["margin"]),seed=SEED,draws=DRAWS)
    ar.put(root/"verdict.json",verdict)
    print(verdict,flush=True)
    for v in focus:
        if v["group"]in ("all","earlier","matched"):
            print(v["group"],v["panel"],v["best"],*(round(float(v[j]),9)for j in ("error","other","lo","hi")))
    archive(home,root,[*files,"split_means.csv","primary.csv","verdict.json"],"pack186_")


if __name__=="__main__":
    folder,path,id0,key=sys.argv[1:]
    root=Path(folder)
    home=Path(path)
    if id0=="summary":report(root,home,key)
    else:
        i=int(id0)
        p.f.b.timecheck()
        score(root,home,key,i)
        until=time.time()+2700
        while not all((root/f"ok{j}.json").is_file()for j in SLOTS):
            assert time.time()<until and not any("Traceback" in t.read_text()for t in root.glob("log*.log"))
            time.sleep(3.)
        if i<len(JOBS):boot(root,key,i,locked(home,key)[-1])
        print("end",i,flush=True)
