"""Two budgets on the same trajectory of AdamW optimization.

All methods are driven by the same pre-sampled indices for a given
seed. The timed arm is the last completed checkpoint before the cap,
independent of any accuracy. Training can continue for the second arm.
No validation or reserve data are touched during optimization.
"""
from hashlib import sha256
import time
import numpy as np
import torch
from continuum25 import practice as P

FIXED=32768
QUANTUM=512
MAXIMUM=262144
BATCH=128
LIMIT=300.
LR=.00034


def sync(device):
    if device!="cpu":
        torch.cuda.synchronize()


def snapshots(model):
    return {k:v.detach().clone()for k,v in model.state_dict().items()}


class Trajectory:
    """Moving parameter average on one optimizer trajectory.

    Clock includes every update and every evaluation of the average.
    All readers can use it. Train one net. At each endpoint export
    one net and do not combine per-seed predictions.
    """
    def __init__(self,model,enabled):
        self.enabled=enabled
        self.state=model.state_dict()
        self.live=[self.state[k] for k,v in model.named_parameters()]
        self.mean=[v.clone()for v in self.live] if enabled else self.live
        self.keys=[k for k,v in model.named_parameters()]

    @torch.no_grad()
    def update(self,n):
        assert self.enabled
        eta=max(.016,16./n)
        torch._foreach_mul_(self.mean,1.-eta)
        torch._foreach_add_(self.mean,self.live,alpha=eta)

    @torch.no_grad()
    def copy(self,dest):
        mix=dict(zip(self.keys,self.mean))
        for k,t in self.state.items():
            dest[k].copy_(mix.get(k,t))


def choose_cap(history,fixed,cap):
    rows=[(s,t)for s,t in history if t<=cap]
    if not rows:
        raise RuntimeError("no eligible checkpoint")
    if history[-1][0]<fixed or history[-1][1]<=cap:
        raise RuntimeError("incomplete budget")
    return {"time":rows[-1],"fixed":next(v for v in history if v[0]==fixed)}


def fit(factory,objective,data,seed,device="cuda",stream=None,limit=LIMIT,
        fixed=FIXED,batch=BATCH,quantum=QUANTUM,maximum=MAXIMUM,lr=LR,average=True):
    graph=device!="cpu"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(factory,objective,data,seed,device,s,limit,fixed,batch,quantum,maximum,lr,average)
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
    ids=P.sampler(data,maximum,batch,seed*7+6,device)
    index=torch.empty_like(ids[0])
    timed=snapshots(model)
    equal=snapshots(model)
    smoothing=Trajectory(model,average)
    sync(device)
    setup=time.monotonic()-t0
    def update():
        adam.zero_grad(set_to_none=True)
        v=torch.cat([z.index_select(0,j)for z,j in zip(data,index.unbind())],0).flatten(0,1)
        x,y=v[:,:75],v[:,75:]*40.
        p,q=model(x)
        obj=objective(p,y,q,model)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.8)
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
        if not all(torch.isfinite(v).all()for v in state.values()):
            raise ArithmeticError("nonfinite weights")
    return model,stats,results
