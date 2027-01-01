"""Inference only. No held waveforms or measured results enter this module."""
from pathlib import Path
import math,sys,time,numpy as np,torch
from . import acquire386 as a,array387 as v,kin388 as h,value394 as c,net398 as nn,learn400 as m
from .registry import ar,table,save
from .report69 import archive
ROOT="freeze401a"
PRIMARY="Chord"
NEURAL=("MaskEarly","MaskNet")
STANDARD=("Zero","Common","Linear","Cubic","Fourier","Matern","Scaled","History")
DIRECT=("Center","Nearby","Proper","Phase","Fit","Soft","Cone","Motion","Local","Simple","TwoStage")
HEAVY=("CV","Blend","Stack","Adapt","Increment","PatchCV","PatchBlend","PatchStack","PatchAdapt","PatchIncrement",
       "Design","Aperture","Exchange","NoAngle","NoOpposite","Shadow","AllViews")
ROUTES=("Chord","Constrained","Open","WithoutOpposite","WithoutLocal","MixOnly","StackOnly")
NAMES=(*STANDARD,*DIRECT,*NEURAL,*HEAVY,*ROUTES)
assert len(set(NAMES))==len(NAMES)
def tick():
    torch.cuda.synchronize()
    return time.monotonic()
def simple(d,z,kind):
    start=tick()
    base=v.base(d,z,kind)
    plain={key:u@z for key,u in base.items()}
    mid=tick()
    plain.update(v.local(d,z,kind))
    return plain,dict(standard=mid-start,lag=tick()-mid)
def decide(d,z,kind,store,stats,feat):
    tr,te=a.mask(d.n,kind)
    start=time.monotonic()
    _,phase=c.shifted(d,z,tr)
    phase=phase[te]
    mid=d.radius.mean()*a.FS/d.c-v.SAMPLES[0]
    t=np.arange(v.Q)-mid
    taper=np.clip((326.-abs(t))/88.,0.,1.)
    def gate(outer,inner):
        T=lambda y:v.invert(y*phase,False)
        return np.fft.rfft((1.-taper)*T(outer)+taper*T(inner),axis=-1)[...,v.USED]/phase
    pos,blind,fan=feat
    contrast=np.clip((stats["corr"]-.38)/.40,0.,1.)
    reach=np.clip((fan-.04)/.35,0.,1.)*np.clip((12.-blind)/6.,0.,1.)
    support=(reach*contrast)[:,None]
    border=np.clip((pos-1.)/4.,0.,1.)[:,None]
    blend=store["Blend"];proj=store["Adapt"]
    missing=store["Shadow"]
    local=store["PatchIncrement"]
    wave=local
    image=proj
    def merge(high,low):
        return low+support*(high-low)
    def main():
        # Far signals use increment-only calibration in the shell and conditional
        # ridge inside. Nearby signals trust a scaled stencil, tempered by the
        # cross-validated full-aperture model. Both endpoints share one waveform.
        patch=.75*local+.25*blend
        lifted=gate(wave,image)
        high=patch+border*(lifted-patch)
        shadow=gate(.5*(missing+store["PatchAdapt"]),missing)
        return merge(high,shadow)
    result={}
    times={"prepare":time.monotonic()-start}
    # Compare against decisions based on the same fitted candidates and four validation folds.
    choices=[
        ("Chord",main),
        ("Constrained",lambda:missing+support*(gate(wave,image)-missing)),
        ("Open",lambda:gate(wave,image)),
        ("WithoutOpposite",lambda:store["NoOpposite"]+support*(store["Proper"]-store["NoOpposite"])),
        ("WithoutLocal",lambda:gate(store["Increment"],proj)),
        ("MixOnly",lambda:gate(store["PatchBlend"],blend)),
        ("StackOnly",lambda:gate(store["PatchStack"],store["Stack"]))]
    for key,f in choices:
        t=time.monotonic()
        result[key]=f()
        times[key]=time.monotonic()-t
    return result,times
def infer(d,z,kind,bank,order):
    def net():
        t=tick()
        results,audit=nn.infer(d,z,kind)
        return results,dict(neural=tick()-t,early=audit[0]["seconds"])
    def phys():
        t=tick()
        store,r,feat=m.assemble(d,z,kind,bank)
        common=tick()-t
        routes,rt=decide(d,z,kind,store,r,feat)
        keep={k:store[k]for k in (*DIRECT,*HEAVY)}
        return {**keep,**routes},dict(common=common,**r,**{"extra_"+k:x for k,x in rt.items()}),feat
    ordinary,log=simple(d,z,kind)
    if order:
        n,nlog=net()
        p,plog,feat=phys()
    else:
        p,plog,feat=phys()
        n,nlog=net()
    X={**ordinary,**p,**n}
    assert set(X)==set(NAMES)
    assert all(x.shape==z.shape and np.isfinite(x).all() for x in X.values())
    return X,dict(**log,**plog,**nlog),feat
def task(root,home,i):
    init=tick()
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    rows=[]
    for j in range(2):
        t=tick()
        d=v.measured(home,j)
        bank=h.geom(d)
        elapsed=tick()-t
        for k in range(i,48,8):
            obj=d.ids[6+k//2]
            kind=a.MASKS[k%2]
            assert obj not in a.DEV
            tr,te=a.mask(d.n,kind)
            label=f"d{j}i{k}"
            t=tick()
            z=v.preprocess(d.observed(obj,kind))
            io=tick()-t
            before=tick()
            X,perf,feat=infer(d,z,kind,bank,(j+k//2+k%2)%2)
            wall=tick()-before
            p=root/(label+".npz")
            digest=save(p,est=np.stack([X[key].astype(np.complex64)for key in NAMES]),features=feat,tr=tr,te=te)
            rows.append(dict(device=j,k=k,subject=obj,layout=kind,sha=digest,shard=i,initial=elapsed,io=io,total=wall,**perf))
            print("frozen",j,k,round(wall,2),round(tick()-init,1),flush=True)
    ar.put(root/f"r{i}.json",dict(rows=rows))
    print("end",i,round(tick()-init,1),flush=True)
def summary(root,home):
    rows=[r for i in range(8)for r in ar.get(root/f"r{i}.json")["rows"]]
    rows.sort(key=lambda r:(r["device"],r["k"]))
    assert len(rows)==96
    keys=[]
    for p,r in enumerate(rows):
        j,k=divmod(p,48)
        assert (r["device"],r["k"])==(j,k)
        assert ar.stamp(root/f"d{j}i{k}.npz")==r["sha"]
        keys.append((r["subject"],r["layout"]))
    assert keys[:48]==keys[48:] and len(set(keys))==48
    table(root/"ledger.csv",rows)
    ar.put(root/"sealed.json",dict(source=v.LOCK,primary=PRIMARY,methods=NAMES,
           ledger=ar.stamp(root/"ledger.csv"),predictions=[r["sha"]for r in rows]))
    print("locked",ar.stamp(root/"sealed.json"),len(NAMES),len(rows))
    archive(home,root,["ledger.csv","sealed.json"],"pack401_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:task(root,home,int(job))
