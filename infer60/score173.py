"""H173. Paired and stratified transfer tests on the H172 seal."""
from pathlib import Path
import torch,numpy as np,sys,time
from . import predict172 as p,score150 as s,report150 as r
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr,dot
m=p.m
D=p.data
PRIMARY=p.PRIMARY
SEED=17217373
DRAWS=10000
JOBS=tuple((g,c,k)for g in D.GAPS for c in D.CHAINS for k in s.STATS)
MECH=p.DIAG


def locked(home,key):
    path=home/p.STAGE/"sealed.json"
    assert ar.stamp(path)==key
    d=ar.get(path)
    assert d["control"]==p.LOCK and d["history"]==D.KEY and d["method"]==PRIMARY
    assert tuple(d["extra"])==p.NEW and len(d["predictions"])==128 and len(d["laws"])==8
    old=p.frozen(home)
    assert d["prior"]==old["names"]
    names=d["prior"]+d["extra"]
    assert len(names)==len(set(names))==341+len(p.NEW)
    return d,old,names


def truth(home,k,g):
    root=home/D.INPUT
    assert ar.stamp(root/"inventory.json")==D.KEY
    record=ar.get(root/"inventory.json")[k]
    j=root/"metadata"/(k+".json")
    assert ar.stamp(j)==record["record"]
    key=ar.get(j)["meta"][str(g)]["answer"]
    z=ar.load(root/"answer"/f"{k}{g}.npz",key)["z"]
    assert z.shape==(200,2,16)and z.dtype==np.float64 and np.isfinite(z).all()
    return z


def checked(path,item):
    meta=path.with_suffix(".json")
    assert ar.stamp(meta)==item["metadata"]
    tag=ar.get(meta)
    assert tag["sha"]==item["sha"]
    return ar.load(path,item["sha"]),tag


def gpu(x):return torch.as_tensor(x,device="cuda")


def norm(x):return torch.linalg.vector_norm(x,dim=-1)/4.


def diagnostic(v,info,truth,ref,other,proposal,tag):
    active=info[...,5]>.5
    guess=np.where(active[...,None],proposal,ref)
    np.testing.assert_allclose(v[:,:,0],guess,atol=5.e-12,rtol=1.e-8)
    sel=np.where(active[...,None,None],proposal[:,:,None],other)
    begin=len(p.READERS)
    np.testing.assert_allclose(v[:,:,begin:begin+len(p.LIFT)],sel,atol=5.e-12,rtol=1.e-8)
    y=s.center(truth)
    mass=s.norms(y).sum()
    ticks=np.array([13,14])[None]
    denom=s.norms(y)
    old=s.norms(ref-y)
    current=s.norms(v[:,:,0]-y)
    gain=old-current
    scale=s.norms(proposal-y)
    rows=[]
    for label,keep in (("all",np.ones_like(active)),("use",active),("fallback",~active)):
        err=scale[keep].sum()
        omega=denom[keep].sum()
        epsilon=2.e-10*mass/denom.size
        rows.append(dict(**tag,part=label,count=keep.sum(),used=(keep&active).sum(),
            improved=(keep&(gain>epsilon)).sum(),hurt=(keep&(gain< -epsilon)).sum(),
            gain=gain[keep].sum()/mass,weight=omega/mass,deployed=current[keep].sum()/mass,
            baseline=old[keep].sum()/mass,raw=err/mass,clock_l1=abs(info[...,14]-ticks)[keep].sum(),
            time_hit=(keep&(abs(info[...,14]-ticks)<.5)).sum(),
            **{"sum_"+k:info[...,i][keep].sum()for i,k in enumerate(m.BIAS)}))
    return rows


@torch.no_grad()
def score(root,home,key,index):
    doc,old,names=locked(home,key)
    k,g0=list(D.plans())[index]
    parts=[]
    checks=[]
    conditions=[]
    summary=[]
    for g in (g0,):
        path=p.shared(home/p.STAGE,k,g)
        a,tag=checked(path,doc["laws"][path.name])
        assert tag["panel"]==k and tag["gap"]==g and tag["control"]==p.LOCK
        y=truth(home,k,g)
        proposal,diagnostics=m.weigh(gpu(a["v"]),gpu(a["t"]))[:2]
        proposal=proposal[:,:,0].cpu().numpy()
        series=[]
        base=None
        previous={}
        for clk in D.CHAINS:
            vals=[]
            for i in SLOTS:
                salt=dict(panel=k,gap=g,clock=clk,slot=i)
                ctrl=p.read(home,old,k,g,clk,i)
                file=p.f.out(home/p.STAGE,k,g,clk,i)
                note,meta=checked(file,doc["predictions"][file.name])
                assert meta["identity"]==p.identity(i,k,g,clk,tag["sha"])
                assert meta["names"]==doc["extra"] and tuple(meta["diagnostic"])==m.BIAS
                v=note["pred"]
                np.testing.assert_allclose(note["info"],diagnostics.cpu().numpy(),rtol=1.e-8,atol=1.e-11)
                pred=np.concatenate([ctrl["pred"],v],2)
                assert np.isfinite(pred).all()and pred.shape==(200,2,len(names),16)
                num,den,err=s.compute(pred,y,ctrl["level"])
                if base is None:base=den
                np.testing.assert_array_equal(den,base)
                assert den.sum(1).min()>0.
                vals.append(num)
                checks.append(dict(**salt,methods=len(names),residual=err,zero_shape=int((den[0]==0.).sum()),
                                   zero_full=int((den[1]==0.).sum())))
                idxs=[names.index(j)for j in p.LIFT]
                conditions.extend(diagnostic(v,note["info"],y,ctrl["pred"][:,:,names.index(p.REF)],
                         ctrl["pred"][:,:,idxs],proposal,salt))
            series.append(np.stack(vals))
            z=series[-1].sum(2)/base.sum(1)[None,:,None]
            summary.extend(dict(panel=k,gap=g,clock=clk,metric=label,slot=i,score=arr[names.index(PRIMARY)],
                anchor=arr[names.index(p.REF)],best=names[arr.argmin()],best_score=arr.min())
                for i in SLOTS for label,arr in zip(s.STATS,z[i]))
            runs=ar.get(home/D.INPUT/"metadata"/(k+".json"))["runs"]
            assert [v["file"]for v in runs]==[0]*67+[1]*67+[2]*66
            masks=[("test",np.array([v["split"]=="test"for v in runs]))]
            masks.extend((runs[j]["regime"],np.array([v["file"]==i for v in runs]))
                         for i,j in enumerate((0,67,134)))
            for label,mask in masks:
                assert mask.sum()>0 and base[0,mask].sum()>0.
                x=series[-1][:,0][:,mask].sum(1).mean(0)/base[0,mask].sum()
                i=names.index(PRIMARY)
                other=x.copy()
                other[i]=np.inf
                group=np.array([names.index(v)for v in p.HEADS])
                parts.append(dict(panel=k,gap=g,clock=clk,subset=label,n=mask.sum(),method=x[i],
                      rank=1+int((x<x[i]).sum()),reference=x[names.index(p.REF)],
                      raw=x[names.index("H168_Ungated")],zero=x[names.index("H168_NoGateFallback")],
                      best_old=names[x[:341].argmin()],old_score=x[:341].min(),
                      best_same=names[group[x[group].argmin()]],same_score=x[group].min(),
                      best_all=names[other.argmin()],all_score=other.min()))
            avg=z[:,0].mean(0)
            print(k,g,clk,round(avg[names.index(PRIMARY)],7),names[avg.argmin()],round(avg.min(),7),flush=True)
        token=root/f"score{index}_{g}.npz"
        sha=save(token,cube=np.stack(series),base=base)
        ar.put(token.with_suffix(".json"),dict(key=key,sha=sha,panel=k,gap=g))
    for label,rows in (("checks",checks),("coverage",conditions),("slots",summary),("parts",parts)):
        table(root/f"{label}{index}.csv",rows)
    ar.put(root/f"ok{index}.json",dict(key=key,panel=k))


def boot(root,key,index,names):
    g,clk,metric=JOBS[index]
    seed=np.random.default_rng(SEED)
    def weights(n):return seed.multinomial(n,np.full(n,1./n),size=DRAWS)
    trained=gpu(weights(8)).double()/8.0
    tensors=[]
    slots=[]
    for j,k in enumerate(D.PARTS):
        count=gpu(np.concatenate([weights(n)for n in (67,67,66)],1)).double()
        token=root/f"score{list(D.plans()).index((k,g))}_{g}.npz"
        d=ar.get(token.with_suffix(".json"))
        assert d["key"]==key and d["panel"]==k and d["gap"]==g
        data=ar.load(token,d["sha"])
        m0=s.STATS.index(metric)
        z=gpu(data["cube"][D.CHAINS.index(clk),:,m0])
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
    roster={"all":methods(names),"earlier":methods(names[:341]),"lifted":methods(p.HEADS),
        "matched":methods(p.f.MATCH),"current":methods(p.f.MATCHRAW),"ablate":methods(p.NEW[:len(p.READERS)]),
        "third":methods(["Carbon3_"+k for k in p.c.NAMES]),"kernels":methods(p.f.KERNEL)}
    tag=dict(gap=g,clock=clk,metric=metric)
    summary=[]
    idxs=(*MECH,p.REF,"Orbit_Carbon","Rough_Bessel","Carbon3_Panel","Legacy_Memory","Legacy_AKR",
          "Legacy_Trace","Frozen_H53","Kernel_Smooth","Trans_Relay145","H168_ForecastOnly","H168_Ungated",
          "H168_Carbon4","H168_OneScale","H168_H164","H168_RandomPhase","H168_NoTransport","H168_NoGateFallback")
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
    d,old,names=locked(home,key)
    outputs=[]
    allrows={}
    for tag in ("checks","coverage","slots","scores","margin","parts"):
        rows=[v for j in SLOTS for v in r.read(root/f"{tag}{j}.csv")]
        allrows[tag]=rows
        file=tag+".csv"
        table(root/file,rows)
        outputs.append(file)
    assert len(allrows["checks"])==128 and len(allrows["scores"])==len(names)*5*8
    assert max(float(t["residual"])for t in allrows["checks"])<2.e-11
    extra=[]
    for g in D.GAPS:
        for c in D.CHAINS:
            for label in dict.fromkeys(v["subset"]for v in allrows["parts"]):
                rows=[v for v in allrows["parts"]if v["clock"]==c and int(v["gap"])==g and v["subset"]==label]
                assert len(rows)==4 and len({v["panel"]for v in rows})==4
                n=sum(int(v["n"])for v in rows)
                if label=="test":assert n==120
                extra.append(dict(gap=g,clock=c,subset=label,n=n,**{t:np.mean([float(v[t])for v in rows])
                                 for t in ("method","reference","raw","zero","old_score","same_score","all_score")}))
    table(root/"split_means.csv",extra)
    outputs.append("split_means.csv")
    primary=[v for v in allrows["margin"]if v["metric"]=="shape"and v["gap"]=="14"and v["clock"]=="time"]
    table(root/"primary.csv",primary)
    decision=[v for v in primary if v["group"]=="all"]
    mech=[v for v in primary if v["group"]=="single"and v["best"]in MECH]
    assert len(decision)==6 and len(mech)==6
    passed=lambda v:float(v["lo"])>0. and int(v["undefined"])==0
    win=[v["panel"]for v in decision if v["panel"]in D.PARTS and passed(v)]
    stats=[]
    for clk in D.CHAINS:
        for g in D.GAPS:
            for k in (*D.PARTS,"Common"):
                for part in ("all","use","fallback"):
                    rows=[v for v in allrows["coverage"]if v["clock"]==clk and int(v["gap"])==g and
                        v["part"]==part and (k=="Common"or v["panel"]==k)]
                    assert len(rows)==(32 if k=="Common"else 8)
                    total=lambda a:sum(float(z[a])for z in rows)
                    n=int(total("count"))
                    assert n%8==0
                    if part=="fallback":
                        assert total("hurt")==total("improved")==0 and abs(total("gain"))<1.e-8
                    stats.append(dict(gap=g,clock=clk,panel=k,part=part,requests=n//8,
                        rows=n,used=total("used")/8,hurt=int(total("hurt")),better=int(total("improved")),
                        gain=total("gain")/len(rows),effect=total("deployed")/len(rows),
                        raw=total("raw")/len(rows),baseline=total("baseline")/len(rows),
                        share=total("weight")/len(rows),mae=total("clock_l1")/max(1,n),correct=total("time_hit")/8,
                        **{"mean_"+j:total("sum_"+j)/max(1,n)for j in m.BIAS}))
    table(root/"support.csv",stats)
    def assess(group):
        pool=[v for v in primary if v["group"]==group]
        assert len(pool)==6
        return dict(wins=[v["panel"]for v in pool if v["panel"]in D.PARTS and passed(v)],
            positive=[v["panel"]for v in pool if v["panel"]in D.PARTS and float(v["margin"])>0.],
            common=passed(pool[0]),separate=passed(pool[1]))
    verdict=dict(seal=key,models=len(names),panels=D.PARTS,primary=PRIMARY,success=all(map(passed,decision)),
        mechanism=all(map(passed,mech)),effects={k:assess(k)for k in ("all","earlier","lifted")},
        max_discrepancy=max(float(v["residual"])for v in allrows["checks"]),
        undefined_max=max(int(v["undefined"])for v in allrows["margin"]),seed=SEED,draws=DRAWS)
    ar.put(root/"verdict.json",verdict)
    print(verdict,flush=True)
    for v in primary:
        if v["group"]in ("earlier","all")or v["group"]in ("lifted","single")and v["panel"]=="Common":
            print(v["group"],v["panel"],v["best"],*(round(float(v[j]),7)for j in ("error","other","lo","hi")))
    for z in stats:
        if z["part"]=="use"and z["gap"]==14 and z["clock"]=="time":
            print(z["panel"],z["requests"],z["correct"],z["hurt"],z["better"],round(z["gain"],7))
    archive(home,root,[*outputs,"support.csv","primary.csv","verdict.json"],"pack173_")


if __name__=="__main__":
    name,path,id0,key=sys.argv[1:]
    home=Path(path)
    root=Path(name)
    if id0=="summary":report(root,home,key)
    else:
        i=int(id0)
        p.f.b.timecheck()
        score(root,home,key,i)
        until=time.time()+2700
        while not all((root/f"ok{j}.json").is_file()for j in SLOTS):
            assert time.time()<until and not any("Traceback" in t.read_text()for t in root.glob("log*.log"))
            time.sleep(3.)
        boot(root,key,i,locked(home,key)[-1])
        print("end",i,flush=True)
