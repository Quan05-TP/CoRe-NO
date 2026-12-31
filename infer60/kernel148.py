"""Precompute cluster-only maps and verify that a held corner cannot leak."""
from pathlib import Path
import torch,time,sys,numpy as np
from . import transfer148 as t,batch141 as b,common146 as c,dev141 as dev
from .registry import ar,save,table
from .design80 import ctr,rms

ROOT="kernel148a"
TEST="check148a"


def check(h,q,prior,legacy,g,bank,nested):
    k=len(h)
    assert t.check_inputs(h,g)
    x,y=b.l.gather(h,g)
    old=t.evidence(h,g,prior,legacy,nested)
    worst=[]
    for j in range(4):
        bad=h.clone()
        index=b.l.past(g)[2][5*j:5*j+5].flatten()
        bad[:,index]=bad[:,index]*-3.3+.012
        flip=ctr(b.kr.packet(bad,q[:,:1],g)[0].double())
        raw=t.strict_bank(bad,g)
        new=t.evidence(bad,g,prior,legacy,raw)
        torch.testing.assert_close(old[:,j],new[:,j],atol=1.e-9,rtol=2.e-8)
        torch.testing.assert_close(raw[:,j],nested[:,j],atol=1.e-9,rtol=2.e-8)
        v=bank[:,j*5:j*5+5]
        w=flip[:,j*5:j*5+5]
        torch.testing.assert_close(v,w,atol=1.e-9,rtol=2.e-8)
        worst.append(float((v-w).abs().max()))
    return max(worst)


def file(root,p,g):return root/f"{p}{g}.npz"


def read(home,p,g):
    f=file(home/ROOT,p,g)
    card=ar.get(f.with_suffix(".json"))
    assert (card["panel"],card["gap"],card["key"])==(p,g,b.NEW)
    a=ar.load(f,card["sha"])
    assert set(a)=={"k","nest"}
    return [torch.as_tensor(a[k],device="cuda")for k in ("k","nest")]


@torch.no_grad()
def run(root,home,i):
    device="cuda"
    start=b.timecheck()
    # The large Vort panel is split into four chunks per gap. Build
    # each geometric library once per worker. Exact same maps for all seeds.
    g=b.GAPS[i//4]
    slot=i%4
    items=[("Vort",300*slot,300*(slot+1))]
    if slot<3:
        p=("Wake","Layer","Ood")[slot]
        items.insert(0,(p,0,None))
    for p,a,e in items:
        name=f"{p}{g}_{a}"
        f=root/(name+".npz")
        if f.with_suffix(".json").exists():
            assert ar.get(f.with_suffix(".json"))["sha"]==ar.stamp(f)
            continue
        h,q=[u[a:e]for u in b.observed(home,p,g,device)]
        t0=b.clock(device)
        k=ctr(b.kr.packet(h,q,g)[0].double())
        t1=b.clock(device)
        nest=t.strict_bank(h,g)
        t2=b.clock(device)
        print("computed",i,p,g,a,len(h),round(t1-t0,2),round(t2-t1,2),flush=True)
        assert k.shape==(len(h),20+q.size(1),30,16) and nest.shape==(len(h),4,20,30,16)
        sha=save(f,k=k.cpu().numpy(),nest=nest.cpu().numpy())
        ar.put(f.with_suffix(".json"),dict(panel=p,gap=g,key=b.NEW,sha=sha,start=a,n=len(h),
                                 library=t1-t0,nested=t2-t1,slot=i,queries=q.size(1)))
    print("end",i,round(b.clock(device)-start,2),flush=True)


def collect(root):
    data=[]
    for p,g in c.plans():
        items=[]
        for a in (range(0,1200,300)if p=="Vort"else(0,)):
            f=root/f"{p}{g}_{a}.npz"
            d=ar.get(f.with_suffix(".json"))
            assert (d["panel"],d["gap"],d["key"],d["start"])==(p,g,b.NEW,a)
            data.append(d)
            items.append(ar.load(f,d["sha"]))
        f=file(root,p,g)
        sha=save(f,**{k:np.concatenate([item[k]for item in items])for k in ("k","nest")})
        ar.put(f.with_suffix(".json"),dict(panel=p,gap=g,key=b.NEW,sha=sha))
        print("collected",p,g,flush=True)
    table(root/"performance.csv",data)
    print("end collect",flush=True)


@torch.no_grad()
def trial(home,device="cpu"):
    torch.set_num_threads(1)
    for p,g,(h,q,prior,traces,k),y in dev.rows(home,0,device,choose=("Thermal",)):
        h,q,prior,traces,k=[w[:2]for w in (h,q,prior,traces,k)]
        q=q[:,:2]
        start=time.monotonic()
        bank=ctr(b.kr.packet(h,q,g)[0].double())
        nest=t.strict_bank(h,g)
        a=t.evidence(h,g,prior,traces,nest)
        print("geometry",g,nest.shape,a.shape,round(time.monotonic()-start,3),flush=True)
        print("leak test",check(h,q,prior,traces,g,bank,nest))
        direct=b.read_legacy(home,0,"time",p,g)[:2,:2]
        toy=torch.cat((prior[:,:20,None].expand(-1,-1,direct.size(2),-1),direct),1)
        pred,data=t.combine(h,q,g,prior[:,:22],traces[:,:22],bank,toy,a)
        print("transfer",g,pred.shape,data.shape,flush=True)
    print("end test",flush=True)


if __name__=="__main__":
    job,path,slot=sys.argv[1:]
    root,home=Path(job),Path(path)
    if slot=="test":trial(home)
    elif slot=="collect":collect(root)
    else:run(root,home,int(slot))
