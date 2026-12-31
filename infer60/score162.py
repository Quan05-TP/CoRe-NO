"""H162. Open H153 answers only against committed H154 and H161 prediction locks."""
from pathlib import Path
import torch,numpy as np,sys,time
from . import predict161 as p,score150 as s,report150 as r
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr,dot
m=p.m
D=p.data
PRIMARY=m.MAIN
SEED=16116273
DRAWS=10000
JOBS=tuple((g,c,k)for g in D.GAPS for c in D.CHAINS for k in s.STATS)
MECH=("Anchor160","Proposed160","Sign160","NoState160","Cert160")


def locked(home,key):
    path=home/p.STAGE/"sealed.json"
    assert ar.stamp(path)==key
    d=ar.get(path)
    assert d["control"]==p.LOCK and d["history"]==D.KEY and d["method"]==PRIMARY
    assert tuple(d["extra"])==p.NEW and len(d["predictions"])==256 and len(d["laws"])==16
    old=p.frozen(home)
    assert d["prior"]==old["names"]
    names=d["prior"]+d["extra"]
    assert len(names)==len(set(names))==424
    return d,old,names


def truth(home,k,g):
    root=home/D.INPUT
    assert ar.stamp(root/"inventory.json")==D.KEY
    record=ar.get(root/"inventory.json")[k]
    j=root/"metadata"/(k+".json")
    assert ar.stamp(j)==record["record"]
    key=ar.get(j)["meta"][str(g)]["answer"]
    z=ar.load(root/"answer"/f"{k}{g}.npz",key)["z"]
    assert z.shape==(30,10,16)and z.dtype==np.float64 and np.isfinite(z).all()
    return z


def checked(path,item):
    meta=path.with_suffix(".json")
    assert ar.stamp(meta)==item["metadata"]
    tag=ar.get(meta)
    assert tag["sha"]==item["sha"]
    return ar.load(path,item["sha"]),tag


def gpu(x):return torch.as_tensor(x,device="cuda")


def norm(x):return torch.linalg.vector_norm(x,dim=-1)/4.


def coverage(x,keep,y):
    _,a,b,_=m.direction(x,y,y[...,0]*0.,keep,steps=128)
    unit=(norm(y)+norm(x).masked_fill(~keep,0.).amax(-1)).clamp_min(1.e-24)
    eps=2.e-9*unit
    assert torch.all(a<=b+eps)
    return a.clamp_min(0.),b,eps


def diagnostic(v,info,truth,brackets,tag):
    low,up,eps=brackets
    get=lambda k:ctr(gpu(v[:,:,p.NEW.index(k)]))
    y=ctr(gpu(truth))
    base=get("Anchor160")
    main=get(PRIMARY)
    raw=get("Ungated160")
    strict=get("Cert160")
    w,rho,width=[gpu(info[...,j])for j in (7,18,11)]
    assert torch.all((0.<=w)&(w<=1.)&(rho>=0.)&(width>=0.))
    inside=up+eps<=rho
    outside=low>rho+eps
    changed=norm(strict-base)>eps
    dist=norm(base-y)
    den=norm(y).sum().clamp_min(1.e-40)
    gain=dist-norm(main-y)
    increase=dist.square()-norm(strict-y).square()
    claim=w*(2.-w)*width.square()
    scale=(dist+norm(strict-y)+width+eps)
    violates=increase+eps*scale*4.<claim
    assert not torch.any(inside&violates)
    rows=[]
    for part,mask in (("all",torch.ones_like(w,dtype=torch.bool)),("accepted",w>.5),("cert_move",changed)):
        count=lambda a:int((mask&a).sum())
        total=lambda x:float(x[mask].sum())
        rows.append(dict(**tag,subset=part,n=count(mask),inside=count(inside),outside=count(outside),
            unresolved=count(~(inside|outside)),violations=count(violates),cert_changed=count(changed),
            cert_hurt=count(norm(strict-y)>dist+eps),better=count(gain>eps),worse=count(gain< -eps),
            claimed=total(claim),realized=total(increase),gain=total(gain)/float(den),
            active_gain=total(gain)/max(total(norm(y)),1.e-40),displacement=total(norm(main-base))/float(den),
            mass=total(norm(y))/float(den),raw=total(norm(raw-y))/float(den),gate=total(w),
            finite_lower=total(low),finite_upper=total(up),radius=total(rho)))
    return rows


@torch.no_grad()
def score(root,home,key,index):
    doc,old,names=locked(home,key)
    k=D.PARTS[index]
    checks=[]
    conditions=[]
    summary=[]
    for g in D.GAPS:
        path=p.shared(home/p.STAGE,k,g)
        a,tag=checked(path,doc["laws"][path.name])
        assert tag["panel"]==k and tag["gap"]==g and tag["control"]==p.LOCK
        y=truth(home,k,g)
        x=gpu(a["pred"]).flatten(2,3)[:,:,:,0]
        brackets=coverage(x,gpu(a["keep"]),ctr(gpu(y)))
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
                assert meta["names"]==doc["extra"] and tuple(meta["diagnostic"])==m.STATS
                v=note["pred"]
                if i not in previous:previous[i]=v[:,:,:len(m.ALL)].copy()
                np.testing.assert_array_equal(v[:,:,:len(m.ALL)],previous[i])
                pred=np.concatenate([ctrl["pred"],v],2)
                assert np.isfinite(pred).all()and pred.shape==(30,10,424,16)
                num,den,err=s.compute(pred,y,ctrl["level"])
                if base is None:base=den
                np.testing.assert_array_equal(den,base)
                assert den.sum(1).min()>0.
                vals.append(num)
                checks.append(dict(**salt,methods=len(names),residual=err,zero_shape=int((den[0]==0.).sum()),
                                   zero_full=int((den[1]==0.).sum())))
                if clk==D.CHAINS[0]:
                    conditions.extend(diagnostic(v,note["info"],y,brackets,salt))
            series.append(np.stack(vals))
            z=series[-1].sum(2)/base.sum(1)[None,:,None]
            summary.extend(dict(panel=k,gap=g,clock=clk,metric=label,slot=i,score=arr[names.index(PRIMARY)],
                anchor=arr[names.index("Anchor160")],best=names[arr.argmin()],best_score=arr.min())
                for i in SLOTS for label,arr in zip(s.STATS,z[i]))
            avg=z[:,0].mean(0)
            print(k,g,clk,round(avg[names.index(PRIMARY)],7),names[avg.argmin()],round(avg.min(),7),flush=True)
        token=root/f"score{index}_{g}.npz"
        sha=save(token,cube=np.stack(series),base=base)
        ar.put(token.with_suffix(".json"),dict(key=key,sha=sha,panel=k,gap=g))
    for label,rows in (("checks",checks),("coverage",conditions),("slots",summary)):
        table(root/f"{label}{index}.csv",rows)
    ar.put(root/f"ok{index}.json",dict(key=key,panel=k))


def boot(root,key,index,names):
    g,clk,metric=JOBS[index]
    seed=np.random.default_rng(SEED)
    def weights(n):return seed.multinomial(n,np.full(n,1./n),size=DRAWS)
    count=gpu(weights(30)).double()
    trained=gpu(weights(8)).double()/8.0
    tensors=[]
    slots=[]
    for j,k in enumerate(D.PARTS):
        token=root/f"score{j}_{g}.npz"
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
    roster={"all":methods(names),"earlier":methods(names[:341]),"lifted":methods(["Move_"+k for k in p.LIFT]),
        "matched":methods(p.f.MATCH),"current":methods(p.f.MATCHRAW),"ablate":methods(m.ALL),
        "third":methods(["Carbon3_"+k for k in p.c.NAMES]),"kernels":methods(p.f.KERNEL)}
    tag=dict(gap=g,clock=clk,metric=metric)
    summary=[]
    idxs=(*MECH,"Ungated160","Plain160","NoClock160","Strong160","Scale_Adaptive","Scale_Spatial",
          "Orbit_Carbon","Rough_Bessel","Rough_Original","Carbon3_Panel","Carbon3_Null","Legacy_Memory",
          "Legacy_AKR","Legacy_Trace","Frozen_H53","Kernel_Smooth","Trans_Relay145")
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
            margin(family,k,names[int(ids[which[0,j]])],low[:,j],a[:,j,ident],.025/8)
    for k in idxs:
        i=names.index(k)
        margin("single","Common",k,macro[:,i],macro[:,ident],.025/5 if k in MECH else .025)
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
    for tag in ("checks","coverage","slots","scores","margin"):
        rows=[v for j in SLOTS for v in r.read(root/f"{tag}{j}.csv")]
        allrows[tag]=rows
        file=tag+".csv"
        table(root/file,rows)
        outputs.append(file)
    assert len(allrows["checks"])==256 and len(allrows["scores"])==424*9*8
    assert max(float(t["residual"])for t in allrows["checks"])<2.e-11
    primary=[v for v in allrows["margin"]if v["metric"]=="shape"and v["gap"]=="14"and v["clock"]=="time"]
    table(root/"primary.csv",primary)
    decision=[v for v in primary if v["group"]=="all"]
    mech=[v for v in primary if v["group"]=="single"and v["best"]in MECH]
    assert len(decision)==10 and len(mech)==5
    passed=lambda v:float(v["lo"])>0. and int(v["undefined"])==0
    win=[v["panel"]for v in decision if v["panel"]in D.PARTS and passed(v)]
    stats=[]
    for g in D.GAPS:
        for k in (*D.PARTS,"Common"):
            for subset in ("all","accepted","cert_move"):
                rows=[v for v in allrows["coverage"]if int(v["gap"])==g and
                    v["subset"]==subset and (k=="Common"or v["panel"]==k)]
                assert len(rows)==(64 if k=="Common"else 8)
                total=lambda a:sum(float(z[a])for z in rows)
                n=int(total("n"))
                assert int(total("inside")+total("outside")+total("unresolved"))==n
                stats.append(dict(gap=g,panel=k,subset=subset,mean_requests_per_slot=n/8.,rows=n,
                    **{t:int(total(t))for t in ("inside","outside","unresolved","violations","better","worse",
                                              "cert_changed","cert_hurt")},gate=total("gate")/max(1,n),
                    gain=total("gain")/len(rows),displacement=total("displacement")/len(rows),
                    relative_weight=total("mass")/len(rows)))
    table(root/"support.csv",stats)
    verdict=dict(seal=key,models=len(names),panels=D.PARTS,primary=PRIMARY,success=all(map(passed,decision)),
       mechanism=all(map(passed,mech)),wins=win,positive=[v["panel"]for v in decision if
         v["panel"]in D.PARTS and float(v["margin"])>0.],
       max_discrepancy=max(float(v["residual"])for v in allrows["checks"]),
       undefined_max=max(int(v["undefined"])for v in allrows["margin"]),seed=SEED,draws=DRAWS)
    ar.put(root/"verdict.json",verdict)
    print(verdict,flush=True)
    for v in decision+mech:print(v["panel"],v["best"],*(round(float(v[j]),7)for j in ("error","other","lo","hi")))
    for z in stats:
        if z["panel"]=="Common"and z["gap"]==14:print(z)
    archive(home,root,[*outputs,"support.csv","primary.csv","verdict.json"],"pack162_")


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
