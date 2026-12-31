"""Challenge transfer measurements from fixed, source-only calibrations."""
from pathlib import Path
import sys,torch,time,numpy as np
from . import train130 as tr,dev129 as test
from .registry import table,ar


@torch.no_grad()
def run(root,home,i,total,stage):
    torch.set_num_threads(1)
    begin=time.time()
    names=(tr.lead.ARMS+tr.EXTRA+("H53",))if stage==117 else tr.refs.ARMS
    assert total==8
    selected=home/tr.SELECTION
    clocks=("time","fixed","early")
    entries=[]
    stats=[]
    control=[]
    checks={}
    for clk in clocks:
        for k in names:
            file=tr.path(selected,k,clk,i)
            row=ar.get(file.with_suffix(".json"))
            checks[file.name]=row["model"]
            model=tr.load(selected,checks,k,clk,i)
            for p in tr.d.ALL:
                for g in tr.GAPS:
                    ex=tr.build(home,p,g,i,k,clk)
                    y,w=test.evaluate(model,ex)
                    item=dict(panel=p,slot=i,method=k,clock=clk,gap=g,
                       sample="check"if p in tr.d.CHALLENGE else "source")
                    entries.append(dict(**item,error=y[0]))
                    if k==tr.BASE:
                        stats.append(dict(**item,**dict(zip(tr.m.INFO,w))))
                        for key,err in zip(tr.m.OPTIONS,y):control.append(dict(**item,variant=key,error=err))
            print("row",i,k,clk,round(time.time()-begin),flush=True)
    prefix=f"dev{stage}_{i}"
    table(root/(prefix+".csv"),entries)
    if control:
        table(root/(f"control{i}.csv"),control)
        table(root/(f"stats{i}.csv"),stats)
    print("end",stage,i,len(entries),round(time.time()-begin),flush=True)


if __name__=="__main__":
    job,path,stage,i,n=sys.argv[1:]
    run(Path(job),Path(path),int(i),int(n),int(stage))
