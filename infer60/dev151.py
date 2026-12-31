"""Earlier acoustics and convection. Locked H149 is not changed by this replay."""
from pathlib import Path
import sys,torch,numpy as np,time,csv
from . import fore149 as f,dev141 as d,score150 as s
from .registry import ar,save,table,SLOTS
from .report69 import archive

ROOT="replay151a"
SELECT=("Thermal","Scatter","Elastic","Arena","Drop","Vortex")
LABELS=f.COLUMNS+("Frozen_H53",)+f.KERNEL+tuple("Base_"+k for k in f.b.c.BASIC)


def compare(p,g,y,z,names,slot,clk):
    err=s.norms(s.center(z)-s.center(y)[:,:,None]).sum((0,1))/s.norms(s.center(y)).sum()
    return [dict(panel=p,gap=g,slot=slot,clock=clk,method=n,error=v)for n,v in zip(names,err)]


def measure(model,raw,iterations=6):
    t=lambda:f.b.clock("cuda")
    x=raw.flatten(0,1)
    def replay():
        return torch.cat([model(v)for v in x.split(128)])
    with torch.no_grad():
        a=replay()
        start=t()
        for _ in range(iterations):b=replay()
        elapsed=(t()-start)/iterations
        torch.testing.assert_close(a,b)
    return elapsed


@torch.no_grad()
def run(root,home,i,key):
    start=f.b.timecheck()
    assert key==f.clocks(home)
    prior=f.b.frozen.p.anchor(home,i,"cuda")
    banks={clk:f.read.selected(home,i,clk,key)for clk in f.b.CLOCKS}
    speed=[]
    diag=[]
    rows=[]
    for p,g,(h,q,a,tr,bank),y in d.rows(home,i,"cuda",choose=SELECT):
        raw,scale,_=f.t.prepare(h,q,g,prior)
        nested=f.t.strict_bank(h,g)
        leak=f.cache.check(h[:2],q[:2],a[:2],tr[:2],g,bank[:2],nested[:2])
        print("input",p,g,i,leak,flush=True)
        for clk,(m,old)in banks.items():
            names,x=f.read.combine(m,old,raw,scale)
            assert names==f.t.NATIVE
            pred,info=f.score_maps(h,q,g,a,tr,bank,x,nested)
            full= torch.cat((pred,a[:,20:,None],bank[:,20:],tr[:,20:]),2)
            assert full.size(2)==len(LABELS)and full.isfinite().all()
            if p=="Thermal" and g==14 and clk=="time":
                by_name={**old[117],**old[118],**m}
                keys=tuple(by_name)
                for r in keys[i:]+keys[:i]:
                    elapsed=measure(by_name[r],raw)
                    speed.append(dict(slot=i,reader=r,seconds=elapsed,windows=raw.size(0)*raw.size(1),
                             queries=q.size(0)*q.size(1),calls=6,history=20,params=sum(v.numel()for v in by_name[r].parameters())))
            yy=y.cpu().numpy()
            zz=full.cpu().numpy()
            dd=info.cpu().numpy()
            rows+=compare(p,g,yy,zz,LABELS,i,clk)
            tag=dict(panel=p,gap=g,clock=clk,slot=i,leak=leak)
            one=s.diagnostic(LABELS,zz,dd,yy,tag)
            diag.append(one)
            print("check",p,g,clk,round(one["score"],6),round(one["raw"],6),round(one["anchor"],6),flush=True)
    table(root/f"speed{i}.csv",speed)
    table(root/f"diag{i}.csv",diag)
    table(root/f"slot{i}.csv",rows)
    print("end",i,len(rows),round(f.b.clock("cuda")-start,3),flush=True)


def read(file):
    with file.open()as u:return list(csv.DictReader(u))


def collect(root,home):
    rows,diag,perf=[sum([read(root/f"{name}{i}.csv")for i in SLOTS],[])for name in ("slot","diag","speed")]
    assert len(rows)==len(LABELS)*2*8*len(SELECT)*2
    assert len(diag)==8*4*len(SELECT)and len(perf)==16*8
    results=[]
    for clk in f.b.CLOCKS:
        for p in SELECT:
            for g in f.b.GAPS:
                vals=[r for r in rows if r["panel"]==p and r["gap"]==str(g)and r["clock"]==clk]
                def record(k):
                    v=[float(y["error"])for y in vals if y["method"]==k]
                    assert len(v)==8
                    return np.mean(v)
                out=sorted(((record(k),k)for k in LABELS))
                leader=out[0][1]
                target=record(f.MAIN)
                choice=min(f.MATCH,key=record)
                rank=1+sum(e<target for e,k in out)
                results.append(dict(panel=p,gap=g,clock=clk,method=f.MAIN,error=target,rank=rank,
                          leader=leader,best=record(leader),matched=choice,matched_value=record(choice),
                          **{k:record(k)for k in (f.RAW,f.BASE,f.H,"Base_AKR","Base_Trace",*f.MECHANISM)}))
                if clk=="time":print(p,g,rank,round(target,6),leader,round(record(leader),6),choice,round(record(choice),6))
    table(root/"panels.csv",results)
    table(root/"diag.csv",diag)
    table(root/"speed.csv",perf)
    table(root/"all.csv",rows)
    archive(home,root,["panels.csv","diag.csv","speed.csv","all.csv"],"pack151_")


if __name__=="__main__":
    folder,path,index,key=sys.argv[1:]
    root,home=Path(folder),Path(path)
    assert folder==ROOT and f.clocks(home)==key
    if index=="summary":collect(root,home)
    else:run(root,home,int(index),key)
