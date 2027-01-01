"""Reuse all H149 reader and control implementations for frozen prediction.
No scoring functions and no observation-dependent model selection.
"""
from pathlib import Path
import torch,sys,numpy as np
from . import bases276 as data
from .fore149 import (b,t,slot,single,read,score_maps,exterior,ctr,complete,out,
                      COLUMNS,CONTROL,KEYS,clocks)
from .registry import ar,save,table,SLOTS
from .report69 import archive

STAGE="control277a"
MAX="ae2e43e5854862ebbdd527b9f13c45160b64851ec19d978ff8a1c9fd0b001839"


def identity(i,p,g,clk,key):
    assert key==MAX
    return dict(slot=i,panel=p,gap=g,clock=clk,source=key,inventory=data.KEY,
                prior=b.frozen.p.DIGEST[i],teacher=KEYS[117],control=KEYS[118])


@torch.no_grad()
def run(home,root,i,key):
    start=b.timecheck()
    tic=lambda:b.clock("cuda")
    import time
    paths=[data.file(home/data.ROOT,p,g,k).with_suffix(".json")for p,g in data.plans()for k in ("classic","spectral")]
    for it in range(800):
        if all(path.is_file()for path in paths):break
        time.sleep(3.)
    else:raise TimeoutError("precomputed controls")
    net,models=slot(home,i,key)
    print("loaded",i,tic()-start,flush=True)
    for p,g in data.plans():
        tags=[identity(i,p,g,clk,key)for clk in b.CLOCKS]
        if all(complete(out(root,p,g,clk,i),tag)for clk,tag in zip(b.CLOCKS,tags)):continue
        pack=data.gather(home,p,g)
        h,q,legacy,level,bank,nested=pack
        begin=tic()
        direct=b.valid_h53(net,h,q,g)
        middle=tic()
        ext,analytical=exterior(h,q,g,direct,legacy,bank)
        analytic=tic()
        assert t.check_inputs(h,g)
        features,scale,y=t.prepare(h,q,g,net)
        ready=tic()
        print("prepared",p,g,i,len(h),round(ready-begin,2),flush=True)
        for clk,tag in zip(b.CLOCKS,tags):
            f=out(root,p,g,clk,i)
            if complete(f,tag):continue
            chunk,old,full=models[clk]
            info=read.integrity(features,chunk[read.PRIMARY])
            t0=tic()
            value=single(features,scale,chunk,old)
            t1=tic()
            newer,diag=score_maps(h,q,g,direct,legacy,bank,value,nested)
            t2=tic()
            other=ctr(b.c.raw(h,q,g,full,legacy,batch=8).double())
            t3=tic()
            names=COLUMNS+ext+tuple(b.c.NAMES)
            assert len(names)==len(set(names))and set(CONTROL)<=set(names)
            v=ctr(torch.cat((newer,analytical,other),2))
            assert v.shape==(*q.shape[:2],len(names),16)
            assert diag.shape==(*q.shape[:2],len(t.RECORDS))
            assert v.isfinite().all()and diag.isfinite().all()
            assert torch.allclose(v[:,:,names.index("Legacy_Trace")],ctr(
                   legacy[:,20:,b.c.BASIC.index("Trace")].double()),rtol=1.e-9,atol=1.e-10)
            assert torch.allclose(v[:,:,names.index("Lens_H53")],direct[:,20:],
                                  rtol=1.e-9,atol=1.e-10)
            assert torch.allclose(v[:,:,names.index("Rough_Prior")],direct[:,20:],
                                  rtol=1.e-9,atol=1.e-10)
            costs=dict(prior=middle-begin,analytic=analytic-middle,inputs=ready-analytic,
                       bank=t1-t0,decision=t2-t1,legacy=t3-t2)
            sha=save(f,pred=v.cpu().numpy(),info=diag.cpu().numpy(),level=level.double().cpu().numpy())
            ar.put(f.with_suffix(".json"),dict(identity=tag,sha=sha,shape=list(v.shape),
                    names=names,diagnostic=t.RECORDS,times=costs,checks=info))
            print("panel",i,p,g,clk,len(names),round(tic()-start,2),flush=True)
        del features,scale
    print("end",i,round(tic()-start,2),flush=True)



def seal(root,home):
    doc={}
    names=None
    performance=[]
    for p,g in data.plans():
        for clk in data.CHAINS:
            for i in SLOTS:
                path=out(root,p,g,clk,i)
                assert complete(path,identity(i,p,g,clk,MAX))
                tag=ar.get(path.with_suffix(".json"))
                if names is None:names=tag["names"]
                assert tag["names"]==names and tag["shape"]==[data.data.counts(p),2,len(names),16]
                assert all(np.isfinite(v)for v in tag["checks"].values())
                doc[path.name]=dict(sha=tag["sha"],metadata=ar.stamp(path.with_suffix(".json")))
                performance.append(dict(panel=p,gap=g,slot=i,clock=clk,**tag["times"],**tag["checks"]))
    assert len(names)==341 and len(doc)==16*len(data.PARTS)
    table(root/"times.csv",performance)
    table(root/"common.csv",[ar.get(data.file(home/data.ROOT,p,g,k).with_suffix(".json"))
              for p,g in data.plans() for k in ("classic","spectral")])
    ar.put(root/"sealed.json",dict(names=names,source=MAX,history=data.KEY,predictions=doc,
               common=ar.stamp(root/"common.csv"),times=ar.stamp(root/"times.csv")))
    print("controls",len(names),len(doc),ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["common.csv","times.csv","sealed.json"],"pack277_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE and clocks(Path(path))==MAX
    if i in ("seal","summary"):seal(Path(name),Path(path))
    else:run(Path(path),Path(name),int(i),MAX)
