"""Evaluate a fixed chart on every exterior proxy and on the current packet."""
from pathlib import Path
import sys,time,torch
from . import layout74 as l, choose81 as ch, neural_dev81 as nc
from . import opened80 as dev, controls85 as control, offset81 as dc,adapt74 as ad
from .registry import ar,save,table

KEY="6c3a508f450f07ee001a6a52490e851af5c018dd7511e36db51215eaa0acde38"
CLOCKS=("fixed","time","early")


def chart(model,q,g,batch=128):
    # The update and vote of Chart81 are exactly zero. A dummy history
    # permits the identical chart on historical folds without label access.
    assert model.name=="Chart81" and model.flags[0]==0
    z=[]
    for a in q.flatten(0,1).split(batch):
        h=a.new_zeros(len(a),4060)
        x,r=nc.n.prepare(h,a,g)
        z.append(model(x).double()*r)
    return torch.cat(z).unflatten(0,q.shape[:2])


def path(home,n,g,i,clock):
    return home/f"{n}_{g}_{clock}_{i}.npz"


def read(home,n,g,i,clock):
    f=path(home,n,g,i,clock)
    w=ar.get(f.with_suffix(".json"))
    assert w["key"]==KEY
    return torch.as_tensor(ar.load(f,w["sha"])["pred"])


@torch.no_grad()
def run(root,home,i,parts,phase,device):
    torch.set_num_threads(3 if device=="cpu"else 1)
    tick=time.time()
    if phase=="chart":
        assert parts==8
        models={k:ch.models(home,i,k,KEY,device,names=["Chart81"])["Chart81"]for k in CLOCKS}
    records=[]
    for j,(n,d,g,h,q,y)in enumerate(dev.studies(home,(14,4),device)):
        if phase!="chart"and j%parts!=i:continue
        obs=control.history(h,q,g)
        if phase=="chart":
            # The CPU and CUDA implementations can have small differences.
            for k,model in models.items():
                dest=path(root,n,g,i,k)
                z=chart(model,obs,g)
                assert z.isfinite().all()
                s=path(home/"valid81a",n,g,i,k)
                w=ar.get(s.with_suffix(".json"))
                assert w["key"]==KEY
                v=torch.as_tensor(ar.load(s,w["sha"])["pred"][:,:,w["labels"].index("Chart81")])
                u=z[:,20:].cpu()
                delta=float((u-v).abs().amax())
                ratio=delta/float(v.abs().amax().clamp_min(1.e-24))
                sha=save(dest,pred=z.cpu().numpy())
                ar.put(dest.with_suffix(".json"),dict(sha=sha,key=KEY,delta=delta,ratio=ratio))
                records.append(dict(panel=n,gap=g,clock=k,slot=i,delta=delta,ratio=ratio))
        else:
            assert phase=="control" and device=="cpu"
            dest=root/f"{n}{g}.npz"
            linear=control.linear(h,q,g)
            dc0=torch.cat([dc.offsets(a,b,g)for a,b in zip(h.split(24),q.split(24))])
            packet=ad.akr(obs,g,0)
            sha=save(dest,legacy=linear.numpy(),dc=dc0.numpy(),akr=packet.numpy())
            ar.put(dest.with_suffix(".json"),dict(sha=sha,labels=control.BASIC,dc=dc.NAMES+dc.VOTE))
        print(n,g,i,len(h),round(time.time()-tick,2),flush=True)
    if phase=="chart":table(root/f"replicate{i}.csv",records)
    print("end",i,phase,flush=True)


if __name__=="__main__":
    job,base,slot,parts,phase,device=sys.argv[1:]
    run(Path(job),Path(base),int(slot),int(parts),phase,device)
