"""Training clock with an independent reserve for very fast models.

Derived from design43.clock.fit. The first random draws have exactly
the original shape and seed, even on devices where changing the shape
would change the prefix. The extra index allocation counts toward time.
"""
from hashlib import sha256
import time
import numpy as np
import torch
from escape30.budget import sync,snapshots,Trajectory,choose_cap


FIXED=16384
QUANTUM=256
MAXIMUM=524288
BATCH=128
LIMIT=150.
LR=.00054


def fit(factory,data,seed,device="cuda",stream=None,limit=LIMIT,
        fixed=FIXED,batch=BATCH,quantum=QUANTUM,maximum=MAXIMUM,lr=LR,average=True):
    graph=device!="cpu"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(factory,data,seed,device,s,limit,fixed,batch,quantum,maximum,lr,average)
            finally:
                current.wait_stream(s)
    assert fixed%quantum==0 and maximum%quantum==0 and quantum>=16
    sync(device)
    t0=time.monotonic()
    torch.manual_seed(seed)
    # Each arm pays for its own required preprocessing in factory.
    model=factory().to(device)
    model.train()
    sync(device)
    init=time.monotonic()-t0
    adam=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),weight_decay=.013,
                          capturable=graph,fused=graph)
    # Separate reproducible draws of equal size across models. Using
    # randint on a batch-sized block avoids nested launches per step.
    generator=torch.Generator(device=device).manual_seed(7*seed+6)
    assert maximum==524288
    ids=torch.cat([torch.randint(len(data),(262144,batch),device=device,generator=generator)
                   for _ in range(2)])
    index=torch.empty_like(ids[0])
    timed=snapshots(model)
    equal=snapshots(model)
    smoothing=Trajectory(model,average)
    sync(device)
    setup=time.monotonic()-t0
    def update():
        adam.zero_grad(set_to_none=True)
        v=data.index_select(0,index)
        obj=model.loss(v,None)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        adam.step()
        return obj
    rows=[]
    for i in range(maximum):
        index.copy_(ids[i])
        if i==12 and graph:
            tape=torch.cuda.CUDAGraph()
            with torch.cuda.graph(tape,stream=stream):
                val=update()
        if i<12 or not graph:
            val=update()
        else:
            tape.replay()
        if average and (i+1)%16==0:
            smoothing.update(i+1)
        if (i+1)%quantum:
            continue
        # Account for all computations including fitting transforms and
        # graph capture, plus previous checkpoint bookkeeping. Snapshot
        # copies are not needed in a one-budget production run.
        sync(device)
        elapsed=time.monotonic()-t0
        ok=elapsed<=limit
        if ok:
            smoothing.copy(timed)
        if i+1==fixed:
            smoothing.copy(equal)
        rows.append((i+1,elapsed))
        if i+1==quantum or (i+1)%(quantum*16)==0 or (not ok and i+1>=fixed):
            loss=float(val)
            step=float(next(iter(adam.state.values()))["step"])
            if not np.isfinite(loss)or step!=i+1:
                raise ArithmeticError(("invalid step",step,i+1,loss))
            print("step",i+1,"seconds",round(elapsed,3),"loss",round(loss,6),flush=True)
        if not ok and i+1>=fixed:
            break
    sel=choose_cap(rows,fixed,limit)
    assert sel["time"][0]>=quantum
    stats=dict(history=rows,used=sel,setup=setup,init=init,limit=limit,fixed=fixed,
               maximum=maximum,lr=lr,batch=batch,seed=seed,quantum=quantum,
               parameters=sum(p.numel()for p in model.parameters()),
               final_loss=float(val),average=average,draw=sha256(ids[:fixed].cpu().numpy().tobytes()).hexdigest())
    results={"fixed":equal,"time":timed}
    for state in results.values():
        if not torch.stack([torch.isfinite(v).all()for v in state.values()]).all():
            raise ArithmeticError("nonfinite weights")
    return model,stats,results
