"""Opened study test of band transfer. New public panels are excluded."""
from pathlib import Path
import time,sys,torch
from . import bands114 as old,response115 as law,opened80 as dev
from .registry import table,ar


@torch.no_grad()
def run(root,home,lane,count):
    torch.set_num_threads(1)
    start=time.time()
    rows=[]
    for j,(n,g,args,dc,y)in enumerate(old.d.setup(home)):
        if j%count!=lane:continue
        x=args[0]
        unit=x[1][:,20:]
        views=old.op.conditional(*old.a.load(home,n,g),unit,g)
        kn=old.d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        core=old.r.solve(*x)[0]
        for slot in range(8):
            chart=old.nt.read(home/"history88a",n,g,slot,"time")
            z,d=law.evaluate(args,kn,core,views,chart)
            e,full=dev.ratios(z+dc[...,None,None],y)
            for i,arm in enumerate(law.NAMES):
                rows.append(dict(panel=n,gap=g,slot=slot,arm=arm,error=e[i],full=full[i],
                    **{k:float(d[...,j].mean())for j,k in enumerate(law.INFO)}))
        print("done",n,g,len(rows),round(time.time()-start,2),flush=True)
    table(root/f"response{lane}.csv",rows)
    print("end",lane,flush=True)


if __name__=="__main__":
    name,home,i,t=sys.argv[1:]
    run(Path(name),Path(home),int(i),int(t))
