"""Observation-only interfaces for prospective reevaluation after H132."""
from pathlib import Path
import time,sys,torch,numpy as np
from . import read132 as old,controls85 as c,spectrum102 as kr,prior119 as frozen
from . import data122 as dev,opened80 as orig,layout74 as l
from .registry import ar,save,table
from .design80 import ctr,rms
from reach53.budget import configure,clock

KEYS={117:old.PIN[117],118:"731cdea77baec35382445f01d32deb46277ae55145c06ff30a5ca01cf2de20f9"}
NEW="3170c95efc15785bf5ede6893b594f604dabbf486dd1def49e361f399ef7fcf7"
PARTS=("Wake","Layer","Vort","Ood")
GAPS=(14,4)
CLOCKS=("time","fixed")
TRAIN=dev.TRAIN
VALID=dev.CHALLENGE
CLASSES=tuple(c.BASIC)
TEACH=tuple(old.m7.d.ARMS+old.m8.d.ARMS)
assert len(TEACH)==12
ALTS=old.m7.ALT


def observed(home,name,g,device):
    assert name in PARTS and g in GAPS
    root=home/"release140a"
    assert ar.stamp(root/"inventory.json")==NEW
    key=ar.get(root/"inventory.json")[name]["instrument"][str(g)]
    v=ar.load(root/"instrument"/f"{name}{g}.npz",key)
    assert set(v)=={"h","q"}
    return tuple(torch.as_tensor(v[k],device=device)for k in ("h","q"))


def benchmark(h,q,g):
    legacy=c.linear(h,q,g).double()
    baseline=kr.packet(h,q,g)[0].double()
    assert legacy.shape[:3]==(len(h),q.size(1)+20,len(c.BASIC))
    assert baseline.shape[:3]==(len(h),q.size(1)+20,len(kr.NAMES))
    return ctr(legacy),ctr(baseline)


def train_bank(home,i,device,clk):
    d={}
    for n,m in zip((117,118),(old.m7,old.m8)):
        path=home/m.tune.SELECTION/"weights.json"
        assert ar.stamp(path)==KEYS[n]
        models=m.tune.models(home,i,clk,KEYS[n],device)
        d[n]={k:models[k]for k in m.d.ARMS}
    return d


def readout(models,raw,scale):
    v=old.m7.runset(models[117],raw,scale)
    w=old.m8.runset(models[118],raw,scale)
    out=ctr(torch.cat((v[:,:,:6],w,v[:,:,6:]),2))
    assert out.shape[2]==len(TEACH)+len(ALTS)
    return out


def valid_h53(net,h,q,g):
    v=frozen.predict(net,h,q,g)
    assert v.shape==(len(h),20+q.size(1),16)
    return ctr(v)


def timecheck(device="cuda"):
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    configure()
    return clock(device)


def old_rows(home,device):
    for p,d,g,h,q,y in orig.studies(home,device=device):
        yield p,g,h,q,ctr(y.double())


def read_legacy(home,i,clk,p,g):
    ns=[]
    for k in (117,118):
        f=home/f"valid{k}a"/f"{p}_{g}_{clk}_{i}.npz"
        card=ar.get(f.with_suffix(".json"))
        assert card["key"]==KEYS[k]
        x=torch.as_tensor(ar.load(f,card["sha"])["pred"])
        ns.append({s:z for s,z in zip(card["labels"],x.unbind(2))})
    data={**ns[0],**ns[1]}
    return ctr(torch.stack([data[s]for s in TEACH+ALTS],2).double())


@torch.no_grad()
def dry(home,root,i):
    start=timecheck()
    net=frozen.p.anchor(home,i,"cuda")
    bank=train_bank(home,i,"cuda","time")
    for p,_,g,h,q,y in orig.studies(home,choose=("Scatter",),device="cuda",limit=6):
        print("batch",p,g,h.shape,q.shape,flush=True)
        t=clock("cuda")
        raw,level=old.features.prepare(h,q,g,net)
        value=readout(bank,raw,level)
        pred=valid_h53(net,h,q,g)
        prev=frozen.read(home/"prior119a",p,g,i).to(h.device)[:len(h)]
        ref=read_legacy(home,i,"time",p,g).to(h.device)[:len(h)]
        def diff(x,y):return float((x-y).abs().amax()/(x.abs().amax()+1.e-16))
        print("reference",g,diff(pred,prev),diff(value,ref),clock("cuda")-t,flush=True)
        t=clock("cuda")
        a,b=benchmark(h,q,g)
        print("geometry",g,a.shape,b.shape,clock("cuda")-t,flush=True)
        assert ref.shape==value.shape
    print("done",i,clock("cuda")-start,flush=True)


if __name__=="__main__":
    root,path,i=sys.argv[1:]
    dry(Path(path),Path(root),int(i))
