"""Equal device time or equal updates, with order interventions on frozen models."""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[_key]="1"
from io import BytesIO
import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from chronos import audit, neural as lift
from ident import neural as blocks
from . import clockfit, net, panel

ARMS = net.ARMS+("Reverse","Persist")
FIXED = 512


def fixed(arm,x,y,vx,vy,seed,batch=64):
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed+104)
    model = net.build(arm,panel.MASK).to(x.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0005,fused=True)
    indices = torch.randint(len(x),(FIXED,batch),device=x.device,generator=rng)
    ids = indices[0].clone()
    def backward():
        z = model(x.index_select(0,ids))
        clockfit._loss(z,y.index_select(0,ids)).backward()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        backward()
    opt.zero_grad(set_to_none=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        backward()
    best,history = None,[]
    for i in range(FIXED):
        if i%16==0:
            opt.param_groups[0]["lr"] = clockfit._rate(i,FIXED)
        ids.copy_(indices[i])
        g.replay()
        opt.step()
        if (i+1)%(FIXED//8)==0:
            model.eval()
            with torch.no_grad():
                loss=float(clockfit._rmse(model(vx),vy))
            if not np.isfinite(loss):
                raise ValueError("non-finite validation")
            if not history or loss<min(history):
                best=clockfit._state(model)
            history.append(loss)
            model.train()
    model.load_state_dict(best)
    return model.eval(),history,dict(steps=FIXED,batch=batch,device=torch.cuda.get_device_name(),
                                      best_step=(np.argmin(history).item()+1)*(FIXED//8))


def write(root,t,arm,seed,v,meta):
    key=f"{t}.{arm}.{seed}"
    v = np.asarray(v,dtype="f4")
    if not np.isfinite(v).all() or v.shape!=(64,2,100):
        raise ValueError(key)
    b=BytesIO()
    np.savez(b,pred=v)
    bits=b.getvalue()
    row=dict(meta,task=t,arm=arm,seed=seed,prediction_sha256=audit._sha(bits))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        audit._publish(root/"pred"/(key+".npz"),bits,Path(tmp))
        audit._publish(root/"timing"/(key+".json"),audit._encode(row),Path(tmp))


def ready(root,t,arm,seed,spec):
    key=f"{t}.{arm}.{seed}"
    path=root/"timing"/(key+".json")
    if not path.exists():
        return False
    meta=json.loads(path.read_bytes())
    if (meta["prediction_sha256"]!=panel.sha(root/"pred"/(key+".npz")) or
            any(meta.get(k)!=v for k,v in spec.items())):
        raise ValueError("incompatible receipt "+key)
    return True


def work(a):
    if torch.cuda.device_count()!=1 or not 0<=a.slot<a.slots<=8:
        raise ValueError("expose one GPU and select a valid slot")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    code={m.__name__.split(".")[-1]+str(i):panel.sha(m.__file__)
          for i,m in enumerate((net,clockfit,panel,lift,blocks))}
    code["worker"]=panel.sha(__file__)
    for budget in a.budgets:
        root=a.root/budget
        for name in ("pred","timing"):
            (root/name).mkdir(parents=True,exist_ok=True)
        for seed in panel.SEEDS:
            if seed%a.slots!=a.slot:
                continue
            for t in panel.TASKS:
                x,y,vx,vy,q,mu,sd,pins=panel.fetch(a.public,t)
                tensors=[torch.as_tensor(arr,device="cuda") for arr in (x,y,vx,vy,q)]
                spec=dict(code=code,inputs=pins,budget=budget,fp32=True,tf32=False)
                for j in range(len(net.ARMS)):
                    arm=net.ARMS[(j+seed)%len(net.ARMS)]
                    outputs=(arm,"Reverse","Persist") if arm=="Wave" else (arm,)
                    if all(ready(root,t,o,seed,spec) for o in outputs):
                        continue
                    print("start",budget,t,seed,arm,flush=True)
                    start=time.perf_counter()
                    if budget=="time":
                        m,history,meta=clockfit.fit(arm,*tensors[:4],panel.MASK,seed)
                    else:
                        stream=torch.cuda.Stream()
                        stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            m,history,meta=fixed(arm,*tensors[:4],seed)
                        torch.cuda.current_stream().wait_stream(stream)
                    torch.cuda.synchronize()
                    wall=time.perf_counter()-start
                    meta.update(spec,validation=history,full_wall=wall,
                                parameters=sum(p.numel() for p in m.parameters()))
                    with torch.no_grad():
                        for o in outputs:
                            z=tensors[-1]
                            scale=sd
                            if o=="Reverse":
                                z=z[:,[3,2,1,0,4]]
                            if o=="Persist":
                                z=z[:,[4,4,4,4,4]]
                                std=np.sqrt(np.mean(q[:,-1:,panel.MASK]**2,axis=2,keepdims=True)).clip(1.e-8)
                                z=z/torch.as_tensor(std[:,:,:,None],device=z.device)
                                scale=sd*std
                            v=m(z).cpu().numpy()*scale+mu
                            write(root,t,o,seed,v,dict(meta,model=arm))
                    print("done",budget,t,seed,arm,round(wall,3),meta["steps"],flush=True)
                    del m
    print("complete",a.slot,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--slots",type=int,default=1)
    p.add_argument("--slot",type=int,default=0)
    p.add_argument("--budgets",nargs="+",choices=["time","steps"],default=["time","steps"])
    work(p.parse_args())
