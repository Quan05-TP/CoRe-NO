"""H245. How much does knowing the clock help the lifted generator?

Only use opened development inputs and labels. Clock, coefficients and
spatial residuals may NOT be used at deployment. Ratios do not decompose
additively. A lag oracle is used only to diagnose error, never for selection.
"""
import torch,sys,numpy as np
from pathlib import Path
from . import dev244 as dev,report150 as rep
from .registry import ar,table
from .report69 import archive
from .design80 import ctr,rms
w,p,s=dev.w,dev.p,dev.s
STAGE="audit245a"


@torch.no_grad()
def trace(h,q,n,t,y):
    geo=w.w.details(h.device,n)
    lo,hi=geo[1],geo[2]
    u=h[:,geo[0]].double()
    late=q[...,lo].double()
    inc=q[...,hi].double()-late
    ix=torch.arange(len(h),device=h.device)[:,None]
    pos=t.long()-11
    assert 0<=int(pos.min())and int(pos.max())<w.T
    all=[]
    for kind in w.VARIANTS:
        path,_=w.roll(u,n,kind)
        packet=path[ix,pos]
        EY=lambda a:s.norm(ctr(a))
        yt=s.responses(y)
        all.append(torch.stack([EY(packet[:,:,:33]-late).sum(),EY(late).sum(),EY(packet[:,:,33:66]-inc).sum(),
            EY(inc).sum(),EY(s.expand(packet[:,:,75:],y)-yt).sum(),EY(yt).sum(),
            EY((u[:,-1]-u[:,-2])).sum(),EY(s.expand(packet[:,:,75:],y)).sum()],-1))
    return torch.stack(all)


def run(root,home,i):
    p.b.timecheck()
    rows=[]
    for k in p.PARTS[i::8]:
        h,q,n,key=p.observed(home,k)
        y,_,age=s.packet(home,k)
        age=age.to(h.device)
        if k in p.SYN and age.ndim!=2:
            print("unpaired age",k,age.shape,flush=True)
            continue
        assert age.shape==q.shape[:2],(age.shape,k)
        f=dev.file(home/dev.STAGE,k)
        note=ar.get(f.with_suffix(".json"))
        assert note["source"]==key and tuple(note["methods"])==w.MODES
        pred=torch.as_tensor(ar.load(f,note["sha"])["pred"],device=h.device)
        raw=s.responses(y)
        er=rms(ctr(s.expand(pred,y)-raw[:,:,None])).sum((0,1))/rms(ctr(raw)).sum()
        A=sum(trace(a,b,n,c,d)for a,b,c,d in zip(h.split(24),q.split(24),age.split(24),y.split(24)))
        for j,kind in enumerate(w.VARIANTS):
            r=A[j].cpu().tolist()
            rows.append(dict(panel=k,kind=kind,exterior_state=r[0]/r[1],exterior_change=r[2]/r[3],correct_age=r[4]/r[5],
                        amplitude=r[7]/r[5],inferred_age=float(er[j*4+1]),updated=float(er[j*4])))
        print(k,["%.4f"%v for v in list(rows[-len(w.VARIANTS)].values())[2:]],flush=True)
    table(root/f"stats{i}.csv",rows)
    print("end",i,flush=True)


def seal(root,home):
    rows=[v for i in range(8)for v in rep.read(root/f"stats{i}.csv")]
    table(root/"stats.csv",rows)
    for r in rows:
        if r["kind"]=="Lift"and r["panel"]in ("0_Burgers","3_Flux","3_Vortex","3_Driven","2_Burgers"):
            print(r["panel"],*["%.4g"%float(v) for v in list(r.values())[2:]])
    archive(home,root,["stats.csv"],"pack245_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
