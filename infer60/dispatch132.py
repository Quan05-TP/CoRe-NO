"""Balance independent blinded jobs on two hosts with a shared filesystem.

Workers join after their own source fit. A job is atomic at the recorded
group, model and seed. Files use the validated prediction reader. Do not
open answers, and never poll for metrics when scheduling the next job.
"""
from pathlib import Path
import sys,time,torch
from . import apply110 as spec,packet96 as d,common96 as c,state105 as state
from .registry import ar
from reach53.budget import configure,clock


@torch.no_grad()
def run(home,i,kind):
    spec.configure()
    assert ar.stamp(home/spec.PICK/d.SELECTION)==spec.LOCK
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    assert 0<=i<8 and kind in ("common","exterior","states")
    configure()
    start=time.monotonic()
    root=home/spec.ROOT
    log=root/"log"
    rows=sorted(d.plans(home),key=lambda x:(-x[3],x[1]))
    assert len(rows)==10
    def unit(role,row):
        group,tag,g,n,t,sha=row
        target=d.path(root,group,tag,role)
        if d.done(target,spec.LOCK,sha):return
        # GPFS hosts may expose different flock namespaces. An exclusive
        # directory creation must instead succeed in the shared namespace.
        lease=log/("claim_"+role+tag)
        try:lease.mkdir()
        except FileExistsError:return
        try:
            if d.done(target,spec.LOCK,sha):return
            h,q=d.read(home,spec.LOCK,row,"cuda")
            print("begin",role,i,tag,n,t,round(time.monotonic()-start),flush=True)
            def report(k):print("step",role,i,tag,k,n,round(time.monotonic()-start),flush=True)
            tt=clock("cuda")
            torch.cuda.reset_peak_memory_stats()
            if role=="common":
                result=c.common(h,q,g)
                extra=dict(names=c.NAMES)
            else:
                result=state.fit(h,q,g,role,12 if role=="exterior"else state.BATCH,report)
                extra=dict(stage=role)
            sec=clock("cuda")-tt
            peak=torch.cuda.max_memory_allocated()
            if d.done(target,spec.LOCK,sha):return
            d.write(target,spec.LOCK,sha,result,slot=i,seconds=sec,peak=peak,**extra)
            print("ready",role,i,tag,n,round(sec,2),round(time.monotonic()-start),flush=True)
        finally:
            lease.rmdir()
    if kind=="states":
        # Process large work units first. Each of the three independent
        # hypotheses has the same inputs and implementation as in H106.
        jobs=sorted([(k,r)for k in ("free","frozen","base")for r in rows],
             key=lambda x:-(.79 if x[0]=="base"else 1.)*x[1][3])
    else:jobs=[(kind,r)for r in rows]
    for k,r in jobs:unit(k,r)
    print("end",kind,i,round(time.monotonic()-start),flush=True)


if __name__=="__main__":
    kind,path,i=sys.argv[1:]
    run(Path(path),int(i),kind)
