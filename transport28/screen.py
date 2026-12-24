"""Export models for instrument and propagation tests on old cases only."""
from pathlib import Path
import torch
from response26 import pilot as B, retrospective as R
from . import transfer as X, affine as F

def train(archive,history,path,arms,builder,mode="Thermal1Now",seed=1150741,
          steps=4096,**opts):
    path.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.46)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    study=B.data(archive,history,mode,"cuda")
    prev=B.inspect
    try:
        def store(net,past,dev):
            net.eval()
            result=B.P.evaluate(net,past,dev)
            torch.save(net.state_dict(),where)
            net.train()
            return result
        B.inspect=store
        for arm in arms:
            where=path/(arm+str(seed)+".pt")
            if where.exists():
                raise FileExistsError(where)
            data=B.single(mode,arm,seed,*study,steps=steps,scan=(),
                          builder=builder,**opts)
            B.P.publish(where.with_suffix(".json"),data)
    finally:
        B.inspect=prev

def exposed(data,mode,model,kind,seed,target,builder=F.build):
    net,_=builder(mode,kind)
    params=torch.load(model/(kind+str(seed)+".pt"),map_location="cpu",weights_only=True)
    net.load_state_dict(params,strict=True)
    net.eval()
    import numpy as np
    stats={}
    with torch.no_grad():
        for key,(x,y) in data.items():
            t=torch.tensor(x,dtype=torch.float32)
            p,z=net(t)
            tl=lambda v:v[:,net.core].numpy()/40.
            stats[key+"_field"]=tl(p)
            if hasattr(net,"details"):
                pr,q,m,v,w,l,a,u,s=net.details(t)
                stats[key+"_bridge"]=u.numpy()
                stats[key+"_local"]=tl(s)
                stats[key+"_mean"]=tl(m)
                stats[key+"_belief"]=net.probability(F.canonical(t)[0]).numpy()
                stats[key+"_chance"]=q[:,0].sigmoid().numpy()
                stats[key+"_spread"]=v[:,:,net.core].std(1).numpy()/40.
    np.savez(target,**stats)
