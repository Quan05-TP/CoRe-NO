"""Frozen source-only observation value. No test responses or target adaptations."""
from pathlib import Path
import numpy as np
import torch
import sys,time,json
from observatory.inputs import save,sha
from . import prepare,model,train,policy,menu,laws

BUDGETS=("clock","steps")

def gate(net,inputs):
    a,logits=net.transfer(*inputs)
    p=logits.sigmoid()
    active=p>.5
    return (a*active)@net.rot.T,p

@torch.no_grad()
def design(root,t,b,device="cpu"):
    c=prepare.read(root/"cache"/(t+".npz"))
    idx=int(c["cut"])+prepare.N["val"]
    n=prepare.N["cal"]
    x=c["first"][idx:]
    y=c["y"][0,idx:]*c["sd"][0,idx:]
    if len(x)!=n or len(y)!=n:
        raise ValueError("wrong reward split")
    inputs=[torch.tensor(v,device=device) for v in (
        c["z"][:,idx:].reshape(-1,75),np.repeat(np.arange(prepare.PLANS),n),
        c["feat"][:,idx:].reshape(-1,16,40))]
    pilot=prepare.pilot(x)[0]
    rows=[]
    for s in range(8):
        train.receipt(root,t,"Transfer",s)
        state=torch.load(train.paths(root,t,"Transfer",s)[0],map_location="cpu",weights_only=True)
        net=model.Reader("Transfer").to(device).eval()
        net.load_state_dict(state[b])
        pred=gate(net,inputs)[0].cpu().numpy().astype(float).reshape(prepare.PLANS,n,16)
        p=(pred*c["sd"][:,idx:]).transpose(1,0,2)
        rows.append(policy.Policy(x,y,p,pilot))
    result=rows[0]
    result.delta=np.mean([q.delta for q in rows],0)
    norm=policy.rms(y)+.03*policy.rms(x-x.mean(1,keepdims=True))
    result.fixed=int((result.delta*norm[:,None]).mean(0).argmax())
    return result

def run(root,t):
    torch.set_num_threads(1)
    if (root/"labels").exists() or (root/"seal.json").exists():
        raise ValueError("closed")
    for b in BUDGETS:
        start=time.perf_counter()
        reader=design(root,t,b)
        elapsed=time.perf_counter()-start
        prepare.build(root,t,reader,b)
        save(root/"policies"/(t+"."+b+".npz"),delta=reader.delta,
             fixed=reader.fixed,features=reader.x,design_seconds=elapsed,
             total_seconds=time.perf_counter()-start)

if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
