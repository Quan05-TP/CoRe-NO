"""Execution checks on an assigned GPU, using independent inputs only."""
from pathlib import Path
import time,sys,json
import torch
from . import practice as P


def fit(*args,**options):
    # All Autograd leaf accumulators, the optimizer, its warmup updates
    # and the capture itself must live on a common non-default stream.
    current=torch.cuda.current_stream()
    s=torch.cuda.Stream()
    s.wait_stream(current)
    with torch.cuda.stream(s):
        try:
            return P.train(*args,**options,stream=s)
        finally:
            current.wait_stream(s)


def compare(arm,steps,batch):
    torch.manual_seed(712337)
    data=[torch.rand(4096,4,235,device='cuda')*.12 for _ in range(3)]
    dev=(P.C.prepare(torch.randn(2376,75,device='cuda')*.15),
         torch.randn(2376,16,device='cuda')*.01)
    held=[P.feed(u[:128])for u in data]
    records=[]
    times=[]
    for graph in (False,True):
        states=[]
        def track(row,model):
            flat=lambda v:torch.cat([a.detach().flatten()for a in v])
            u=flat(model.parameters())
            v=flat(p.grad for p in model.parameters()if p.grad is not None)
            states.append([row['loss'],u.clone(),v.clone()])
        stream=dict(graph=graph,scan=(12,13,16,steps),on_check=track)
        runner=fit if graph else P.train
        net,t=runner(data,dev,held,arm,21131,steps,batch,**stream)
        times.append(t[-1]['tick']-t[-2]['elapsed'])
        records.append(states)
        del net
    errors=[]
    for j,(a,b)in enumerate(zip(*records)):
        e=[abs(float(a[0])-float(b[0]))]+[float((u-v).abs().max())for u,v in zip(a[1:],b[1:])]
        print("deviation",arm,j,e,flush=True)
        errors.append(e)
        if not all(x<=.000015 for x in e):
            raise ArithmeticError("graph drift")
    return dict(arm=arm,steps=steps,batch=batch,time=times,error=errors,
                ratio=times[0]/times[1],version=str(torch.__version__))


def run(target):
    if not torch.cuda.is_available():
        raise ValueError("GPU required")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    name=torch.cuda.get_device_name()
    if 'A800' not in name:
        raise ValueError(name)
    torch.cuda.set_per_process_memory_fraction(.08)
    results=[]
    for arm in ("Coherent","Dense","Independent","Reverse"):
        q=compare(arm,144,P.DRAWS)
        q["device"]=name
        results.append(q)
        print("ratio",arm,q["ratio"],flush=True)
    P.publish(target,results)
    print("ok",[round(z['ratio'],2)for z in results],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
