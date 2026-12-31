"""Sealed evaluation with two levels of physical location deletion."""
from pathlib import Path
import csv,sys,torch,time,numpy as np
from . import batch141 as b,read146 as read,transfer148 as t,common146 as common
from . import lens142 as lens,orbit144 as first,bessel147 as second,kernel148 as cache
from .registry import ar,table,save,SLOTS
from .design80 import ctr,rms
from .report69 import archive

STAGE="pred149a"
KEYS=b.KEYS
H="Frozen_H53"
MAIN="Trans_Relay145"
RAW="Current_Relay145"
MATCH=tuple("Trans_"+k for k in read.SHARE)
MATCHRAW=tuple("Current_"+k for k in read.SHARE)
BASE="Exterior"
KERNEL=tuple("Kernel_"+k for k in b.kr.NAMES)
DIAG=read.PROBE+read.ABLATE
SHARED=("Trans","Current")
OTHERS=("Limited","Middle","NoShift","Free","Calibrated","Site","Half","Strict","Signed","Solo","Nearest")
INTERVENTIONS=tuple(s+"_Relay145"for s in OTHERS)
CONTROL=(H,BASE,"Lens_Anchor2","Lens_Vote2","Legacy_Trace","Legacy_AKR",
         "Kernel_Local","Legacy_Impulse","Legacy_NoShift","Legacy_H53",
         "Orbit_Carbon","Rough_Bessel","Rough_Original","Rough_Scalar")
CHECKS=tuple("Trans_"+k for k in DIAG)
COLUMNS=(BASE,)+tuple(s+"_"+k for s in SHARED for k in t.NATIVE)+INTERVENTIONS
MECHANISM=("Trans_NoSign145","Trans_NoPath145","Trans_NoTime145",
           "Trans_Reverse145","Trans_Scramble145","Trans_ZeroPath145")
assert len(COLUMNS)==len(set(COLUMNS)) and MAIN in COLUMNS and set(CHECKS)<=set(COLUMNS)


def clocks(home):
    f=home/read.train.SELECTION/"weights.json"
    return ar.stamp(f)


def out(root,p,g,clk,i):
    return root/f"{p}_{g}_{clk}_{i}.npz"


def pred_map(fields):
    views={s:fields[:,:,:,t.EXT.index(s)]for s in SHARED}
    idx=t.NATIVE.index(read.PRIMARY)
    extra=fields[:,:,idx,[t.EXT.index(s)for s in OTHERS]]
    return ctr(torch.cat((fields[:,:,:1,0],*views.values(),extra),2))


def score_maps(h,q,g,prior,legacy,bank,values,nested):
    visible=ctr(legacy.double())
    risk=t.evidence(h,g,prior,visible,nested)
    f,s=t.combine(h,q,g,prior,visible,bank,values,risk)
    torch.testing.assert_close(f[:,:,0,0],f[:,:,-1,0],rtol=1.e-9,atol=1.e-10)
    assert torch.allclose(f[:,:,:,t.EXT.index("Current")],values[:,20:],atol=1.e-10,rtol=1.e-8)
    y=pred_map(f)
    idx=t.NATIVE.index(read.PRIMARY)
    return y,s[:,:,idx]


def exterior(h,q,g,prior,legacy,bank):
    keys,views=lens.estimate(h,q,g,prior,ctr(legacy.double()),bank)
    one,diag=first.core(h,q,g,prior,True)
    two,more=second.core(h,q,g,prior)
    names=(H,)+KERNEL+tuple("Lens_"+k for k in keys)+tuple("Orbit_"+k for k in first.NAMES)+tuple(
                  "Rough_"+k for k in second.NAMES)
    y=ctr(torch.cat((prior[:,20:,None],bank[:,20:],views,one,two),2))
    assert y.isfinite().all()and len(names)==y.size(2)
    return names,y


def gather(home,p,g):
    h,q=b.observed(home,p,g,"cuda")
    legacy,level=common.common(home,p,g,"cuda")
    bank,nested=cache.read(home,p,g)
    assert len(h)==len(bank)==len(nested)==len(legacy)
    return h,q,legacy,level,bank,nested


def slot(home,i,key):
    assert key==clocks(home)
    net=b.frozen.p.anchor(home,i,"cuda")
    models={}
    for clk in b.CLOCKS:
        chunk,old=read.selected(home,i,clk,key)
        full=b.c.c.build(home,i,clk,"read")
        models[clk]=(chunk,old,full)
    return net,models


def single(raw,scale,chunk,old):
    # Avoid pairing a new request with any other input. read.combine
    # calls each predictor independently. Interventions restore buffers.
    names,val=read.combine(chunk,old,raw,scale)
    assert names==t.NATIVE
    return val


def identity(i,p,g,clk,key):
    return dict(slot=i,panel=p,gap=g,clock=clk,source=key,inventory=b.NEW,
                prior=b.frozen.p.DIGEST[i],teacher=KEYS[117],control=KEYS[118])


def complete(f,signature):
    if f.with_suffix(".json").is_file():
        d=ar.get(f.with_suffix(".json"))
        assert d["identity"]==signature and d["sha"]==ar.stamp(f)
        return True
    return False


@torch.no_grad()
def run(home,root,i,key):
    start=b.timecheck()
    tic=lambda:b.clock("cuda")
    net,models=slot(home,i,key)
    print("loaded",i,tic()-start,flush=True)
    for p,g in common.plans():
        tags=[identity(i,p,g,clk,key)for clk in b.CLOCKS]
        if all(complete(out(root,p,g,clk,i),tag)for clk,tag in zip(b.CLOCKS,tags)):continue
        data=gather(home,p,g)
        h,q,legacy,level,bank,nested=data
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


def cards(home,root,key):
    names=None
    panel={}
    records=[]
    f=home/"release140a"/"inventory.json"
    assert ar.stamp(f)==b.NEW and clocks(home)==key
    inv=ar.get(f)
    for p,g in common.plans():
        for clk in b.CLOCKS:
            for i in SLOTS:
                f=out(root,p,g,clk,i)
                sig=identity(i,p,g,clk,key)
                assert complete(f,sig)
                d=ar.get(f.with_suffix(".json"))
                if names is None:names=d["names"]
                assert names==d["names"]and sig==d["identity"]
                assert d["shape"]==[inv[p]["n"],inv[p]["t"],len(names),16]
                assert d["diagnostic"]==list(t.RECORDS)
                assert all(np.isfinite(v)for v in d["checks"].values())
                assert min(d["times"].values())>0.
                panel[f.name]=dict(metadata=ar.stamp(f.with_suffix(".json")),sha=d["sha"])
                records.append(dict(panel=p,gap=g,clock=clk,slot=i,**d["times"],**d["checks"]))
    return panel,records,names


def seal(home,root,key):
    checks,values,names=cards(home,root,key)
    assert len(checks)==128
    table(root/"times.csv",values)
    with (home/cache.ROOT/"performance.csv").open()as handle:
        table(root/"kernel.csv",list(csv.DictReader(handle)))
    doc=dict(method=MAIN,names=names,history=b.NEW,selection=key,teachers=KEYS,
             predictions=checks,times=ar.stamp(root/"times.csv"),kernel=ar.stamp(root/"kernel.csv"))
    ar.put(root/"sealed.json",doc)
    print("locked",len(names),len(checks),ar.stamp(root/"sealed.json"),flush=True)
    archive(home,root,["times.csv","kernel.csv","sealed.json"],"pack149_")


if __name__=="__main__":
    folder,path,index,key=sys.argv[1:]
    home,root=Path(path),Path(folder)
    assert folder==STAGE
    if index=="seal":seal(home,root,key)
    else:run(home,root,int(index),key)
