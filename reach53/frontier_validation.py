"""Stage 2 synthetic transfer check. No public measurements are accepted."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .evaluate import await_fit
from .aperture import COMMON,GAPS
from .aperture_source import choose
from .aperture_fit import CLOCKS,fixed_actions
from .budget import configure,digest,clock
from .frontier import Ray,slopes,solve
from .frontier_train import reader,TRAINED
from .frontier_fit import source,SEEDS
from .frontier_source import SLOTS,COUNT,REGIMES,BATCH,REPEAT,BLOCKS
from .horizon_reduce import raw
from .span_score import rows


def ids(q):
    a=torch.arange(len(q),device=q.device)//(BATCH*REPEAT)
    assert (q[:,COMMON]==(a%3)).all()
    assert len(q)==SLOTS*COUNT
    return (a//3)%len(REGIMES)*3+a%3


@torch.no_grad()
def validate(q,net,chunk=1024):
    m=ids(q)
    info=[]
    for x in q.split(chunk):
        packet=choose(x[:,:-1],x[:,-1].long())
        y=x[:,-17:-1]
        if isinstance(net,Ray):
            dc,b,z,unit=net.path(packet)
            a=solve(z.tanh(),net.name)
            f=(dc+a*b)*unit
            before=(dc+b)*unit
            est=z[:,:1].tanh()
            realized=slopes(y,b*unit,net.radii[:1])
        else:
            f=before=net(packet)
            est=realized=a=torch.zeros_like(y[:,:1])
        t=raw(y.double())
        after=raw((y.double()-f.double()))
        prev=raw((y.double()-before.double()))
        stop=(a==0).double()
        values=torch.cat([t,after,prev,a,stop,est,realized,t[:,:1]*stop,prev[:,:1]*stop,
                          (t[:,:1]==0).double(),(after[:,:1]>t[:,:1]).double()],1)
        info.append(values)
    stats=torch.cat(info).cpu().numpy()
    assert stats.shape==(len(q),14)and np.isfinite(stats).all()
    member=m.cpu().numpy()
    for i,kind in enumerate(REGIMES):
        for j,gap in enumerate(GAPS):
            data=stats[member==i*3+j]
            assert len(data)==len(stats)//(len(REGIMES)*len(GAPS))
            u=data.mean(0)
            yield dict(environment=kind,gap=gap,n=len(data),risk=u[2]/u[0],full=u[3]/u[1],
                       initial=u[4]/u[0],unedited_full=u[5]/u[1],target=u[0],
                       gain=u[6]if isinstance(net,Ray)else None,
                       stop=u[7]if isinstance(net,Ray)else None,
                       forecast=u[8]if isinstance(net,Ray)else None,
                       slope=u[9]if isinstance(net,Ray)else None,
                       stopped_before=u[11]/u[10]if u[10]else None,
                       empty=u[12],loses=u[13])


def run(root,slot,home,old,forge,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=27000)
    torch.cuda.set_per_process_memory_fraction(.38)
    x=source(forge,2)
    seed=SEEDS[slot]
    key=digest(x)
    data=fixed_actions(x,seed+98)
    bank=dict(slot=slot,seed=seed,source=key,action=digest(data[:,-1]),rows=len(data))
    print("validation",slot,key,flush=True)
    for tick in CLOCKS:
        info=[]
        hashes={}
        for name in TRAINED:
            a=clock("cuda")
            net,m=reader((home,old),name,slot,tick)
            assert m["source"]!=key
            part=list(validate(data,net))
            info.extend(dict(tick=tick,seed=seed,reader=name,**v)for v in part)
            hashes[name]=m["file"]
            print("check",tick,name,round(clock("cuda")-a,2),flush=True)
            del net
        out=root/f"{tick}{slot}.csv"
        rows(out,info)
        ar.put(out.with_suffix(".json"),dict(**bank,tick=tick,files=hashes,scores=ar.stamp(out)))
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
