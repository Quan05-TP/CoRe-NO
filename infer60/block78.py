"""Test the block-deletion identity, stability, and exterior information boundaries."""
from pathlib import Path
import sys,torch,numpy as np
from . import impulse78 as m,feature78 as f,compare78 as c,stats78 as st
from .registry import ar,table,SLOTS
from .report69 import archive
from reach53.budget import configure


@torch.no_grad()
def run(home,i,dest):
    configure()
    for v in st.VIEWS:assert st.selection(v)
    out=[]
    for g in (14,4):
        h,p,y=f.sim.fetch(home,i,"field",g,i%4)
        h,p,y=h[:29],p[:29],y[:29]
        mask,obs=m.l.gather(h,g)
        for j in range(3):
            x=mask[:,:,j]
            code,amp=m.encode(g,j,x)
            amp=amp[...,None].clamp_min(amp.mean(1)[:,None,None]*.005+m.EPS)
            u=m.ctr(obs)/amp
            prior=m.prior(g,j,x)/amp
            z=torch.cat((u,u-prior),-1)
            pairs,b,inv,hold=m.maps(code,z)
            worst=0.
            for k,design in enumerate(pairs):
                for r,ridge in enumerate((.06,.45)):
                    for a in range(4):
                        idx=torch.arange(20,device=x.device)//5==a
                        keep=design[:,~idx]
                        w=keep.transpose(1,2)
                        eye=torch.eye(keep.size(-1),device=x.device,dtype=w.dtype)
                        slope=torch.linalg.solve(w@keep+ridge*eye,w@z[:,~idx])
                        direct=design[:,idx]@slope
                        estimated=hold[:,k,r,idx]
                        worst=max(worst,float((direct-estimated).abs().max()))
                        torch.testing.assert_close(direct,estimated,rtol=2.e-9,atol=2.e-9)
            noinfo=code*0.
            test=m.maps(noinfo,z)[3]
            assert torch.allclose(test,torch.zeros_like(test),atol=1.e-9)
            # Check the learned map and row-space leverage in each space.
            book=m.setup(g,h)
            val,capacity=m.readout(g,j,p[:,None,j],book)
            assert torch.isfinite(val).all()
            assert capacity.min()>-1.e-10 and capacity.max()<1.+1.e-9
            out.append(dict(slot=i,gap=g,layout=j,systems=29,comparisons=29*4*4*5*32,
               max_error=worst,low=float(capacity.min()),high=float(capacity.max())))
            print("complete",i,g,j,worst,flush=True)
    table(dest/f"unit{i}.csv",out)
    ar.put(dest/f"result{i}.json",out)
    print("end",i,flush=True)


def collect(home,dest):
    records=[r for i in SLOTS for r in ar.get(dest/f"result{i}.json")]
    assert len(records)==48
    table(dest/"deletion.csv",records)
    print("checked",sum(v["comparisons"]for v in records),max(r["max_error"]for r in records))
    archive(home,dest,["deletion.csv"],"block78_")


if __name__=="__main__":
    stage,slot,path=sys.argv[1:]
    if slot=="collect":collect(Path(path),Path(stage))
    else:run(Path(path),int(slot),Path(stage))
