"""Two budgets on the same trajectory of AdamW optimization.

All methods are driven by the same pre-sampled indices for a given
seed. The timed arm is the last completed checkpoint before the cap,
independent of any accuracy. Training can continue for the second arm.
No validation or reserve data are touched during optimization.
"""
from pathlib import Path
from hashlib import sha256
import time,json,sys,os,subprocess,gc,io
import numpy as np
import torch
from . import practice as P, channels as C, packed as L

FIXED=32768
QUANTUM=512
MAXIMUM=262144
BATCH=128
LIMIT=340.
LR=.00034


def sync(device):
    if device!="cpu":
        torch.cuda.synchronize()


def snapshots(model):
    return {k:v.detach().clone()for k,v in model.state_dict().items()}


@torch.no_grad()
def copy_to(target,model):
    for k,v in model.state_dict().items():
        target[k].copy_(v)


def choose_cap(history,fixed,cap):
    rows=[(s,t)for s,t in history if t<=cap]
    if not rows:
        raise RuntimeError("no eligible checkpoint")
    if history[-1][0]<fixed or history[-1][1]<=cap:
        raise RuntimeError("incomplete budget")
    return {"time":rows[-1],"fixed":next(v for v in history if v[0]==fixed)}


def fit(factory,objective,data,seed,device="cuda",stream=None,limit=LIMIT,
        fixed=FIXED,batch=BATCH,quantum=QUANTUM,maximum=MAXIMUM,lr=LR):
    graph=device!="cpu"
    if graph and stream is None:
        current=torch.cuda.current_stream()
        s=torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return fit(factory,objective,data,seed,device,s,limit,fixed,batch,quantum,maximum,lr)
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
        if (i+1)%quantum:
            continue
        # Account for all computations including fitting transforms and
        # graph capture, plus previous checkpoint bookkeeping. Snapshot
        # copies are not needed in a one-budget production run.
        sync(device)
        elapsed=time.monotonic()-t0
        ok=elapsed<=limit
        if ok:
            copy_to(timed,model)
        if i+1==fixed:
            copy_to(equal,model)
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
               final_loss=float(val),draw=sha256(ids[:fixed].cpu().numpy().tobytes()).hexdigest())
    results={"fixed":equal,"time":timed}
    for state in results.values():
        if not all(torch.isfinite(v).all()for v in state.values()):
            raise ArithmeticError("nonfinite weights")
    return model,stats,results


def sha(f):
    h=sha256()
    with f.open('rb')as g:
        while True:
            b=g.read(1<<20)
            if not b:
                return h.hexdigest()
            h.update(b)


def save(f,state):
    path=f.with_suffix(".wip")
    torch.save({k:v.detach().cpu()for k,v in state.items()},path)
    path.replace(f)
    return sha(f)


def test():
    torch.set_num_threads(1)
    torch.manual_seed(31)
    rows=[torch.randn(38,4,235)*.02 for _ in range(3)]
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.f=torch.nn.Linear(75,166)
            self.register_buffer("core",torch.from_numpy(P.I.CORE.copy()))
        def forward(self,x):
            return self.f(x).split((160,6),1)
    # Warm up optimizer construction once before the clock probe.
    torch.optim.AdamW(Tiny().parameters(),lr=.0001)
    options=dict(device="cpu",fixed=64,batch=6,quantum=16,maximum=8192,limit=.19)
    a,r,w=fit(Tiny,C.objective,rows,8869,**options)
    a1,r1,w1=fit(Tiny,C.objective,rows,8869,**options)
    assert r['draw']==r1['draw']
    for k in w["fixed"]:
        torch.testing.assert_close(w["fixed"][k],w1["fixed"][k],rtol=0.,atol=0.)
    print("time check",r["used"],r1["used"])


if __name__=="__main__":
    test()
