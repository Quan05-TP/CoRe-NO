"""Full-history neural adapters with self deletion by whole exterior corner."""
from pathlib import Path
import sys,torch,time,numpy as np
from . import layout74 as layout,common96 as c,packet96 as d,train81 as tr
from . import speed98 as key,mixture81 as data,history88 as chart
from .design80 import ctr,rms
from reach53.budget import configure,clock

NAMES=tuple(tr.ARMS)
assert len(NAMES)==10


def indices(g,device):
    addresses=layout.past(g)[0]
    label=2*(addresses[:,0]>=0).astype(int)+(addresses[:,1]>=0).astype(int)
    side=torch.as_tensor(label,device=device)
    n=torch.arange(len(side),device=device)
    ids=torch.stack([n[side==i]for i in range(4)])
    assert ids.shape==(4,1015)
    XY=np.column_stack((np.asarray(layout.SHIFTS),np.zeros(4,dtype=int)))
    canonical=addresses[ids.cpu().numpy()]-XY[:,None]
    assert np.all(canonical==canonical[:1])
    maps=n.repeat(4,1)
    # Put the diagonally opposite corner in place of the deleted one.
    # Other corners remain unchanged. No hidden value from the deleted
    # corner may appear via history normalization either.
    for i in range(4):
        maps[i,ids[i]]=ids[3-i]
        assert (side[maps[i]]!=i).all()
    return maps


def predict(models,h,q,g):
    x,_=layout.gather(h,g)
    z=x[:,:,0]
    n,t=q.shape[:2]
    order=indices(g,h.device)
    history=h[:,order].repeat_interleave(5,1)
    query=h[:,None].expand(-1,t,-1)
    H=torch.cat((history,query),1).flatten(0,1)
    Q=torch.cat((z,q),1).flatten(0,1)
    res=[]
    for v,w in zip(H.split(256),Q.split(256)):
        u,a=data.prepare(v,w,g)
        res.append(torch.stack([models[k](u).double()*a for k in NAMES],1))
    output=torch.cat(res).unflatten(0,(n,t+20))
    assert output.isfinite().all()
    return output


def check(models,h,q,g):
    h,q=h[:2],q[:2]
    a=predict(models,h,q,g)
    j=NAMES.index("Chart81")
    f=chart.chart(models["Chart81"],c.c.history(h,q,g),g)
    rel=(a[:,:,j]-f).abs().amax()/f.abs().amax().clamp_min(1.e-19)
    assert rel<.002,rel
    x=layout.past(g)[2]
    for i in range(4):
        k=slice(5*i,5*i+5)
        z=h.clone()
        z[:,x[k].reshape(-1)]*=(-2.)
        v=predict(models,z,q,g)
        torch.testing.assert_close(v[:,k],a[:,k],atol=1.e-12,rtol=1.e-8)
    return float(rel)


@torch.no_grad()
def run(root,i,home):
    assert root==c.ROOT and torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    configure()
    start=time.time()
    stacks={clk:c.n1.tune.models(home,i,clk,key.KEYS[81],"cuda")for clk in d.CLOCKS}
    for row in d.plans(home):
        group,tag,g,n,t,sha=row
        h,q=d.read(home,c.LOCK,row,"cuda")
        for clk,models in stacks.items():
            f=d.path(home/root,group,tag,"donor",i,clk)
            if d.done(f,c.LOCK,sha):continue
            step=clock("cuda")
            z=predict(models,h,q,g)
            span=clock("cuda")-step
            d.write(f,c.LOCK,sha,dict(proxy=z),slot=i,clock=clk,names=NAMES,seconds=span)
        print("ready",tag,i,round(time.time()-start,2),flush=True)
    print("end","donor",i,flush=True)


if __name__=="__main__":
    root,i,home=sys.argv[1:]
    run(root,int(i),Path(home))
