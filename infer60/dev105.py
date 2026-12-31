"""Compare inferred and grid-based propagation on the entire development bank."""
from pathlib import Path
import time,torch,sys
from . import operator105 as op,review98 as old,resolve_dev88 as d,rule84 as r,history88 as net
from . import bridge89 as b,opened80 as opened
from .registry import table,ar
from .design80 import rms,ctr


def load(home,n,g):
    name=home/"scaled103a"/f"{n}{g}.json"
    for t in range(1500):
        if name.exists():break
        time.sleep(2)
    assert name.exists(),name
    return d.tensors(name.with_suffix(".npz"),"z","v","length")


@torch.no_grad()
def run(root,home,i,t):
    torch.set_num_threads(2)
    start=time.time()
    rows=[]
    # Reorder jobs only for the development replay.
    prior=("ZK","Cattaneo","Drop","Elastic","Alfven","Vortex","Plate","Scatter",
           "Thermal","Arena","Exchange","Internal")
    temp=list(d.setup(home))
    for n,g,args,dc,y in sorted(temp,key=lambda z:prior.index(z[0])):
        x,g,k,f,u,t=args
        unit=x[1][:,20:]
        print("waiting",n,g,flush=True)
        a=op.conditional(*load(home,n,g),unit,g)
        z,v=old.profiles(home,n+str(g),len(y))
        period=z.new_tensor([144.,160.,176.]*2)[None].expand(len(z),-1)
        fixed=op.conditional(z,v,period,unit,g)
        # No frozen optimizer in these opened-system caches. Do not
        # report the missing comparison here.
        cache=dict(free=a,base=fixed,frozen=fixed)
        kn=d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        core=r.solve(*x)[0]
        for clk in ("early","fixed","time"):
            chart=net.read(home/"history88a",n,g,i,clk)
            raw,ds=b.evaluate(*args,chart)
            field=op.spatial(x,g,k,raw,ds,core,*kn,chart)
            ans,W=op.answer(cache,field,unit,g)
            e,full=opened.ratios(ans+dc[...,None,None],y)
            for j,arm in enumerate(op.MATCH):
                if arm=="NoScale":continue
                rows.append(dict(panel=n,gap=g,slot=i,clock=clk,arm=arm,error=e[j],full=full[j],
                          gate=float(W[...,31].mean()),active=float(W[...,37].mean()),
                          high=float((W[...,31]>.5).double().mean()),width=float(W[...,32].mean())))
            if clk=="early":
                print("ready",n,g,*["%.5f"%e[j]for j in (8,0,6,9,1,16,17,21)],
                   round(float(W[...,31].mean()),4),round(time.time()-start,2),flush=True)
    table(root/f"report{i}.csv",rows)
    print("end",i,flush=True)


if __name__=="__main__":
    job,home,i,t=sys.argv[1:]
    run(Path(job),Path(home),int(i),int(t))
