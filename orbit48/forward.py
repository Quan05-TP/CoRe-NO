"""Apply one saved H48 fit per reader, clock, seed and physical query."""
import sys,time,os
from pathlib import Path
import torch
import numpy as np
from span41.deploy import residency,path_for,tick
from aperture47 import forward as V,stage as J
from interval46.forward import area,views,pad,root,C,R,D
from . import response as Q,runner as U

MAIN="c4f289a507f9892b0e66eacae32f02d76bc207303a1649acf469a77d283206fb"
J.register(U.OVERLAY)
COUNTS=V.COUNTS
PROPOSAL=Q.PRIMARY
LEARNED=Q.NAMES
EXTRA=Q.REPLAYS
ALL=("Hold",)+LEARNED+EXTRA
read=V.read


def locate(home,k,slot):
    tag="Cross_"+k
    folder=root(home,MAIN)
    bank=R.read(root(home,V.BASE)/"shared"/"Cross.json")["bank"]
    return D.metadata(folder,slot,tag,MAIN,bank),path_for(folder,tag,slot).with_suffix(".pt")


def check(k,out,n):
    assert set(out)==({"pred","confidence"}if k==PROPOSAL else {"pred"})
    if k==PROPOSAL:assert out["confidence"].shape==(n,3,4)
    size=(1+len(EXTRA))if k==PROPOSAL else 1
    assert out["pred"].shape==(size,n,3,16)
    assert all(v.dtype==np.float32 and np.isfinite(v).all()for v in out.values())


def recover(stem,k,n):
    a=R.read(stem.with_suffix(".json"))
    z=C.load(stem.with_suffix(".zip"),a["file"])
    check(k,z,n)
    return z,a


def save(stem,k,z,d):
    check(k,z,d["rows"])
    stem.parent.mkdir(exist_ok=True,parents=True)
    digest=C.pack(stem.with_suffix(".zip"),z)
    R.put(stem.with_suffix(".json"),R.encode(dict(d,file=digest)))


def learned(net,all_x):
    ys=[]
    info=[]
    for j,x in enumerate(all_x):
        outputs=[]
        extras=[]
        for part in x.split(256):
            z=pad(part,256)
            if net.kind==PROPOSAL:
                pred,s,d,q,r,b,projection=net.dispatch(z)
                extras.append(torch.stack([q[:,j],r[:,j],b[:,j],projection[:,j]],1)[:len(part)])
                y=[pred[:,j]*s[:,0]]
                for k in EXTRA:
                    net.mode=k
                    y.append(net(z)[:,j])
                net.mode="Main"
                outputs.append(torch.stack(y)[:,:len(part)])
            else:outputs.append(net(z)[None,:len(part),j])
        ys.append(torch.cat(outputs,1))
        if extras:info.append(torch.cat(extras))
    result=dict(pred=torch.stack(ys,2).cpu().numpy())
    if info:result["confidence"]=torch.stack(info,1).cpu().numpy()
    return result


@torch.no_grad()
def gpu(home,code,slot,keys):
    import fcntl
    U.pinned(home,code)
    D.settings()
    assert slot in range(8)and os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    print("pending",slot,code,time.time(),flush=True)
    with (home/f"vector48{slot}.lock").open("a")as old,(home/f"modal47{slot}.lock").open("a")as lock:
        fcntl.flock(old,fcntl.LOCK_EX)
        fcntl.flock(lock,fcntl.LOCK_EX)
        done=R.read(root(home,MAIN)/f"complete{slot}.json")
        assert done["code"]==MAIN and done["slot"]==slot
        hardware=residency(slot%4)
        p="Cross"
        values={g:read(home,g)for g in keys}
        print("entered",slot,time.time(),flush=True)
        xs={g:[torch.as_tensor(v,device="cuda")for v in views(x,p)]for g,(x,d)in values.items()}
        for k in LEARNED:
            a,path=locate(home,k,slot)
            assert a["gpu"][0]==hardware[0]
            weights=torch.load(path,map_location="cuda")
            start=tick()
            model=Q.Reader(p,k).to("cuda").eval()
            setup=tick()-start
            for clock in U.G.CLOCKS:
                model.load_state_dict(weights[clock],strict=True)
                for g in keys:
                    d=values[g][1]
                    target=area(home,code,g,slot,p,k,clock)
                    if target.with_suffix(".json").exists():
                        recover(target,k,d["rows"])
                        continue
                    start=tick()
                    z=learned(model,xs[g])
                    elapsed=tick()-start
                    save(target,k,z,dict(d,code=code,layout=p,method=k,slot=slot,
                        clock=clock,weights=a["weights"],seconds=elapsed,setup=setup))
            del model,weights
            print("predicted",slot,p,k,round(time.time(),2),flush=True)
        for g in keys:
            R.put(root(home,code)/g/str(slot)/"complete.json",
                  R.encode(dict(values[g][1],slot=slot,code=code,device=hardware[0])))
        print("finished",slot,time.time(),flush=True)


if __name__=="__main__":
    keys=sys.argv[4:]
    assert keys and all(k in COUNTS for k in keys)
    gpu(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),keys)
