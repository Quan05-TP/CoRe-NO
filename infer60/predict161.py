"""Prospective H161. Reads only exterior inputs and sealed H154 estimates."""
from pathlib import Path
import torch,sys,numpy as np
from . import bases154 as data,control154 as old,hull160 as m,panel156 as c,fore149 as f
from .registry import ar,save,table,SLOTS
from .report69 import archive
from .design80 import ctr,rms

LOCK="36b87fb90538fc97ad1fdbf820d939c4e812550e605e7bc426daefb45441ea62"
STAGE="pred161a"
LIFT=("Frozen_H53","Kernel_Smooth","Kernel_Long","Kernel_Aniso","Legacy_AKR",
      "Legacy_Trace","Legacy_Memory","Trans_Relay145")+f.MATCH+f.MATCHRAW
NEW=m.ALL+tuple("Carbon3_"+k for k in c.NAMES)+tuple("Move_"+k for k in LIFT)
assert len(LIFT)==20 and len(NEW)==len(set(NEW))==83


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
    assert d["pred"].shape==(30,10,341,16)
    return d


def mask(t):
    fit,held,now,_,_,amp,_,risk,_,_,_,_,_,_,_,_,lag=t.flatten(2,3).unbind(-1)
    loss=(.18*(fit+.0002).log()+.24*(held+.0003).log())+(.42*(now+.0004).log()+.16*(lag+.003).log())
    loss=loss+.07*torch.log1p(risk.clamp_max(100.))+.22*(amp-2.5).clamp(0.,3.)
    return loss<=loss.amin(-1,True)+.52


def lift(x,keep,v,t,baselines):
    # Replicate the same projection solve for every baseline, and check
    # the first against the original single-method implementation.
    base=torch.cat([v[:,:,m.ALL.index("Anchor160"):m.ALL.index("Anchor160")+1],baselines],2)
    P=v[:,:,m.ALL.index("Ungated160")]
    w,rho=t[...,7],t[...,18]
    n,q,k,d=base.shape
    def extend(u):
        return u[:,:,None].expand(-1,-1,k,*u.shape[2:]).flatten(1,2)
    point=m.direction(extend(x),base.flatten(1,2),extend(rho),extend(keep))[0].reshape_as(base)
    y=ctr(base+w[...,None,None]*(.6*P[:,:,None]+.4*point-base))
    torch.testing.assert_close(y[:,:,0],v[:,:,0],atol=2.e-12,rtol=2.e-8)
    return y[:,:,1:]


def shared(root,p,g):return root/f"laws_{p}_{g}.npz"


def identity(i,p,g,clk,sha):
    return dict(slot=i,panel=p,gap=g,clock=clk,control=LOCK,laws=sha)


@torch.no_grad()
def run(root,home,index):
    doc=frozen(home)
    names=doc["names"]
    ids=[names.index(k)for k in LIFT]
    tic=lambda:f.b.clock("cuda")
    start=f.b.timecheck()
    p=data.PARTS[index]
    for g in data.GAPS:
        h,q,tr,level,bank,_=data.gather(home,p,g)
        path=shared(root,p,g)
        meta=path.with_suffix(".json")
        if not meta.exists():
            a=tic()
            pred,t=m.z.generate(h,q,g)
            b=tic()
            carbon=c.run(h,q,g)[0]
            finish=tic()
            sha=save(path,pred=pred.cpu().numpy(),stats=t.cpu().numpy(),carbon=carbon.cpu().numpy(),
                     keep=mask(t).cpu().numpy())
            ar.put(meta,dict(sha=sha,fit=b-a,carbon=finish-b,panel=p,gap=g,control=LOCK))
        note=ar.get(meta)
        assert note["control"]==LOCK and note["gap"]==g and note["panel"]==p
        record=ar.load(path,note["sha"])
        pred,t,carbon,keep=[torch.as_tensor(record[k],device="cuda")for k in ("pred","stats","carbon","keep")]
        x=pred.flatten(2,3)[:,:,:,0]
        assert x.shape==(30,10,24,16)and keep.any(-1).all()
        print("laws",p,g,round(note["fit"],3),float(keep.double().sum(-1).mean()),flush=True)
        for i in SLOTS:
            net=f.b.frozen.p.anchor(home,i,"cuda")
            a=tic()
            prior=f.b.valid_h53(net,h,q,g)
            b=tic()
            v,diag=m.estimate(h,q,g,prior,tr,bank,pred,t)
            assert (diag[...,16]==keep.sum(-1)).all()
            finish=tic()
            for clk in data.CHAINS:
                key=identity(i,p,g,clk,note["sha"])
                file=f.out(root,p,g,clk,i)
                if f.complete(file,key):continue
                original=read(home,doc,p,g,clk,i)
                base=torch.as_tensor(original["pred"][:,:,ids],device="cuda")
                torch.testing.assert_close(ctr(prior[:,20:]).double(),base[:,:,0],rtol=1.e-6,atol=1.e-9)
                np.testing.assert_allclose(level.cpu().numpy(),original["level"],rtol=1.e-7,atol=1.e-9)
                ts=tic()
                moved=lift(x,keep,v,diag,base)
                costs=dict(prior=b-a,decision=finish-b,matched=tic()-ts)
                out=ctr(torch.cat([v,carbon,moved],2))
                assert out.shape==(30,10,len(NEW),16)and out.isfinite().all()
                sha=save(file,pred=out.cpu().numpy(),info=diag.cpu().numpy())
                ar.put(file.with_suffix(".json"),dict(sha=sha,identity=key,shape=list(out.shape),
                                      names=NEW,diagnostic=m.STATS,times=costs))
            print("row",index,p,g,i,round(tic()-start,1),flush=True)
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
                assert tuple(tag["names"])==NEW and tag["shape"]==[30,10,len(NEW),16]
                outputs[file.name]=dict(sha=tag["sha"],metadata=ar.stamp(file.with_suffix(".json")))
                budget.append(dict(panel=p,gap=g,slot=i,clock=clk,shared_fit=note["fit"],
                                   shared_carbon=note["carbon"],**tag["times"]))
    assert len(laws)==16 and len(outputs)==256
    table(root/"times.csv",budget)
    ar.put(root/"sealed.json",dict(history=data.KEY,control=LOCK,prior=doc["names"],extra=NEW,
        method=m.MAIN,predictions=outputs,laws=laws,times=ar.stamp(root/"times.csv")))
    print(len(doc["names"])+len(NEW),"sealed",ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["times.csv","sealed.json"],"pack161_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
