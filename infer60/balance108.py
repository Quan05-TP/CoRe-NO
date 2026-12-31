"""Optional load balancing for asymmetric A800 hosts.

Only compute the preassigned fixed-grid controls of lanes 4 through 7.
A job starts on lanes 0 through 3 when they reach the network stage and
only if the original owner has not yet started the preceding frozen stage.
The original worker checks the artifact and its hash before skipping it.
This never publishes completion markers on behalf of another worker.
"""
from pathlib import Path
import time,sys,torch
from . import state105 as model, packet96 as data, common96 as c
from reach53.budget import configure,clock


@torch.no_grad()
def run(root,home,i):
    assert root==c.ROOT and i in range(4)
    slot=i+4
    logs=home/root/"log"
    begin=time.monotonic()
    def exists(key,k):
        return (logs/f"{key}{k}.log").exists()
    while not exists("neural",i):
        if exists("frozen",slot) or time.monotonic()-begin>1800:
            print("owner advanced or wait expired",slot,flush=True)
            return
        time.sleep(3)
    if exists("frozen",slot)or exists("base",slot):
        print("owner advanced",slot,flush=True)
        return
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    configure()
    mode="base"
    print("begin",i,slot,time.time(),flush=True)
    for row in reversed(list(c.assign(home,slot,8))):
        group,tag,g,n,t,sha=row
        f=data.path(home/root,group,tag,mode)
        if data.done(f,c.LOCK,sha):continue
        if exists("base",slot) or (logs/f"frozen{slot}.ok").exists():break
        # Stop with a full panel in reserve on the original schedule.
        if exists("frozen",slot):
            waiting=[r for r in c.assign(home,slot,8) if not
                     data.done(data.path(home/root,r[0],r[1],"frozen"),c.LOCK,r[-1])]
            if sum(r[3] for r in waiting)<630:break
        h,q=data.read(home,c.LOCK,row,"cuda")
        tt=clock("cuda")
        torch.cuda.reset_peak_memory_stats()
        out=model.fit(h,q,g,mode,model.BATCH)
        seconds=clock("cuda")-tt
        peak=torch.cuda.max_memory_allocated()
        if exists("base",slot):break
        data.write(f,c.LOCK,sha,out,slot=slot,seconds=seconds,peak=peak,stage=mode)
        print("ready",i,slot,tag,n,round(seconds,3),time.time(),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    root,home,i=sys.argv[1:]
    run(root,Path(home),int(i))
