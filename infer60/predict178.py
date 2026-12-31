"""H178. Transfer the sealed H168 recipe to the shorter history. Estimate fields from observed entries only. No response lookups."""
from pathlib import Path
import torch,sys,numpy as np
from . import bases176 as data,control176 as old,restore167 as m,panel156 as c,hull160 as hull,fore149 as f
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr,rms

LOCK="9ab508f70d57cfa83c43c016cde040a268c3b14b66c6068526112ede576a658d"
STAGE="pred178a"
LIFT=("Frozen_H53","Kernel_Smooth","Kernel_Long","Kernel_Aniso","Legacy_AKR",
      "Legacy_Trace","Legacy_Memory","Trans_Relay145")+f.MATCH+f.MATCHRAW
REF="Trans_Attention117"
PRIMARY="Restore168"
DIAG=("NoPhase","NoLevelUpdate","ColdStart","WrongAge","Invert","NoAxial")
READERS=(PRIMARY,*DIAG,"ForecastOnly","NoUpdate","RandomPhase","ZeroAge","Ungated",
         "Soft","Tight","Natural","BestFit","Uniform","Certificate","NoClockGuard","OneScale",
         "Carbon4","NoTransport","H164","Continuous","ResidualOnly","NoGateFallback")
HEADS=tuple("Same_"+k for k in LIFT)
NEW=tuple('H168_'+k for k in READERS)+HEADS+tuple('Carbon3_'+k for k in c.NAMES)
PRIMARY=NEW[0]
DIAG=NEW[1:7]
assert len(LIFT)==20 and len(set(NEW))==len(NEW)


def frozen(home):
    p=home/old.STAGE/"sealed.json"
    assert ar.stamp(p)==LOCK
    d=ar.get(p)
    assert d["history"]==data.KEY and d["source"]==old.MAX
    assert set(LIFT)<=set(d["names"])and not set(NEW).intersection(d["names"])
    return d


def read(home,doc,p,g,clk,i):
    file=f.out(home/old.STAGE,p,g,clk,i)
    stamp=doc["predictions"][file.name]
    meta=file.with_suffix(".json")
    assert ar.stamp(meta)==stamp["metadata"]
    tag=ar.get(meta)
    assert tag["identity"]==old.identity(i,p,g,clk,old.MAX)
    assert tag["names"]==doc["names"] and tag["sha"]==stamp["sha"]
    d=ar.load(file,stamp["sha"])
    assert d["pred"].shape==(600,2,341,16)
    return d


def shared(root,p,g):return root/f"laws_{p}_{g}.npz"


def identity(i,p,g,clk,sha):
    return dict(slot=i,panel=p,gap=g,clock=clk,control=LOCK,laws=sha)


def choose(v,t,ref,idx):
    z,g,_,_=m.weigh(v[:,:,idx],t[:,:,idx])
    return ctr(ref+(z[:,:,0]-ref)*g[...,5,None])


def variants(v,t,cold,ct,ref,other,carbon):
    val,d,w,keep=m.weigh(v,t)
    z,dt,_,_=m.weigh(cold,ct)
    proposal=val[:,:,0]
    active=(d[...,5]>.5).double()
    a=active[...,None]
    def mix(y,u=a):
        return ctr(ref+(y-ref)*u)
    i=torch.arange(v.size(2),device=v.device)
    cut=(i%10!=5)&(i%10!=8)
    damp=(i%10==4)|(i%10==5)|(i%10==6)
    approve=(dt[...,5]>.5).double()
    nearest=m.m.f.select(v[:,:,:,0],w.argmax(2))
    endpoint=hull.direction(v[:,:,:,0],ref,d[...,17],keep)[0]
    y=mix(proposal)
    x=[y,mix(val[:,:,2]),mix(val[:,:,3]),mix(z[:,:,0],approve[...,None]),mix(val[:,:,4]),
       mix(-proposal),choose(v,t,ref,cut),mix(val[:,:,1]),mix(val[:,:,5]),mix(val[:,:,6]),mix(val[:,:,7]),
       proposal,mix(proposal,d[...,5,None]),mix(proposal,d[...,18,None]),mix(proposal,d[...,19,None]),
       mix(nearest),mix(v[:,:,:,0].mean(2)),mix(endpoint),mix(proposal,(d[...,0,None]<.005).double()),
       choose(v,t,ref,(i//10==2)),val[:,:,2],choose(v,t,ref,damp),mix(val[:,:,1],d[...,18,None]),
       mix(val[:,:,0],d[...,5,None].sqrt()),mix(proposal-val[:,:,5]),ctr(proposal*a)]
    matched=ctr(other+(proposal[:,:,None]-other)*a[...,None])
    out=ctr(torch.cat((torch.stack(x,2),matched,carbon),2))
    assert out.shape==(*v.shape[:2],len(NEW),16)and out.isfinite().all()
    return out,d


@torch.no_grad()
def run(root,home,index):
    doc=frozen(home)
    names=doc["names"]
    ids=[names.index(k)for k in LIFT]
    tic=lambda:f.b.clock("cuda")
    start=f.b.timecheck()
    p,g0=list(data.plans())[index%4]
    for g in (g0,):
        h,q=data.get(home,p,g)
        path=shared(root,p,g)
        meta=path.with_suffix(".json")
        tagpart=root/f"part{index}.npz"
        sl=slice(300*(index//4),300*(1+index//4))
        h,q=h[sl],q[sl]
        if not tagpart.with_suffix(".json").exists():
            a=tic()
            v,t=m.build(h,q,g,compressed=True)
            b=tic()
            cold,ct=m.build(h,q,g,mode="cold",compressed=True)
            mid=tic()
            carbon=c.run(h,q,g)[0]
            finish=tic()
            sha=save(tagpart,v=v.cpu().numpy(),t=t.cpu().numpy(),cold=cold.cpu().numpy(),
                     ct=ct.cpu().numpy(),carbon=carbon.cpu().numpy())
            ar.put(tagpart.with_suffix(".json"),dict(sha=sha,fit=b-a,cold=mid-b,carbon=finish-mid,panel=p,gap=g,control=LOCK))
        if index>=4:continue
        import time
        m0=root/f"part{index+4}.npz"
        until=time.time()+2700
        while not m0.with_suffix(".json").exists():
            assert time.time()<until
            time.sleep(4.)
        ds=[ar.get(r.with_suffix(".json"))for r in (tagpart,m0)]
        assert all(j["panel"]==p and j["gap"]==g and j["control"]==LOCK for j in ds)
        parts=[ar.load(r,j["sha"])for r,j in zip((tagpart,m0),ds)]
        sha=save(path,**{k:np.concatenate([r[k]for r in parts])for k in parts[0]})
        ar.put(meta,dict(sha=sha,fit=sum(j["fit"]for j in ds),cold=sum(j["cold"]for j in ds),
                         carbon=sum(j["carbon"]for j in ds),panel=p,gap=g,control=LOCK))
        note=ar.get(meta)
        assert note["control"]==LOCK and note["gap"]==g and note["panel"]==p
        record=ar.load(path,note["sha"])
        v,t,cold,ct,carbon=[torch.as_tensor(record[k],device="cuda")for k in ("v","t","cold","ct","carbon")]
        assert v.shape==(600,2,60,8,16)
        print("laws",p,g,round(note["fit"],3),round(note["cold"],3),flush=True)
        for i in SLOTS:
            for clk in data.CHAINS:
                key=identity(i,p,g,clk,note["sha"])
                file=f.out(root,p,g,clk,i)
                if f.complete(file,key):continue
                original=read(home,doc,p,g,clk,i)
                ref=torch.as_tensor(original["pred"][:,:,names.index(REF)],device="cuda")
                other=torch.as_tensor(original["pred"][:,:,ids],device="cuda")
                ts=tic()
                out,diag=variants(v,t,cold,ct,ref,other,carbon)
                costs=dict(all_heads=tic()-ts)
                sha=save(file,pred=out.cpu().numpy(),info=diag.cpu().numpy())
                ar.put(file.with_suffix(".json"),dict(sha=sha,identity=key,shape=list(out.shape),
                                      names=NEW,diagnostic=m.BIAS,times=costs))
            print("row",index,p,g,i,round(tic()-start,2),flush=True)
    print("end",index,flush=True)


def seal(root,home):
    doc=frozen(home)
    laws={}
    outputs={}
    budget=[]
    for p,g in data.plans():
        path=shared(root,p,g)
        meta=path.with_suffix(".json")
        note=ar.get(meta)
        assert note["sha"]==ar.stamp(path)
        assert note["panel"]==p and note["gap"]==g and note["control"]==LOCK
        laws[path.name]=dict(sha=note["sha"],metadata=ar.stamp(meta))
        for clk in data.CHAINS:
            for i in SLOTS:
                file=f.out(root,p,g,clk,i)
                assert f.complete(file,identity(i,p,g,clk,note["sha"]))
                tag=ar.get(file.with_suffix(".json"))
                assert tuple(tag["names"])==NEW and tag["shape"]==[600,2,len(NEW),16]
                outputs[file.name]=dict(sha=tag["sha"],metadata=ar.stamp(file.with_suffix(".json")))
                budget.append(dict(panel=p,gap=g,slot=i,clock=clk,shared_fit=note["fit"],
                                   cold=note["cold"],shared_carbon=note["carbon"],**tag["times"]))
    assert len(laws)==4 and len(outputs)==64
    table(root/"times.csv",budget)
    ar.put(root/"sealed.json",dict(history=data.KEY,control=LOCK,prior=doc["names"],extra=NEW,
        method=PRIMARY,predictions=outputs,laws=laws,times=ar.stamp(root/"times.csv")))
    print(len(doc["names"])+len(NEW),"sealed",ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack178_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
