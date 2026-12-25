"""Post-freeze development test on numerical integrations, off cluster.

The development archive supplies source arrays only. The procedural
stress tests are not independent external benchmark systems. In the
heat test each starting state has four related parameter settings.
"""
import sys,time,gc
from pathlib import Path
import numpy as np
import torch
from continuum25 import intake as I
from . import execute,plan as A,interface,curriculum,scenes,rollout,soundcheck,laws,stage
from inverse29 import generators
from inverse29.stage import subset

SEEDS=(617103,617121,617146)
MODE=A.MODE
CANDIDATES=("DynamicCouple","SymWide")
ACTIONS=("Model","NoNet","NoTrust","NoJoint","Symmetry","Reverse","Ray","Before",
         "NoShot","Direct","Squared","NoDrift","Global","Profile","Convective","Interpolate")
BATCH=20
STEPS=8192


def cases():
    data,wide,bands,group=[],[],[],[]
    for i in range(8):
        rows,k=soundcheck.design(MODE,30,1883521+i)
        data.append(rows)
        wide.append(np.repeat([0,1],60))
        bands.append(k)
        group.append(np.tile(np.repeat(np.arange(30)+30*i,2),2))
    for j,(n,m) in enumerate(((64,48),(80,64))):
        solver=rollout.Fluid(256,"cuda",1850623+3*j,n,m)
        step=solver.advance()
        for i,warm in enumerate((96,288,512,880)):
            rows=solver.read(step,MODE,warm)
            data.append(rows.flatten(0,1))
            wide.append(np.full(1024,j+2))
            bands.append(np.full(1024,i))
            group.append(240+(4*j+i)*256+np.repeat(np.arange(256),4))
    q=torch.cat(data,0)
    return q[:,:75].contiguous(),q[:,75+I.CORE].contiguous(),*map(np.concatenate,(wide,bands,group))


def training(archive):
    with np.load(archive)as z:
        rows=[torch.as_tensor(z["study_"+k+"_"+MODE],device="cuda")for k in I.FAMILIES]
    # Identical quota as the full run. The development archive is smaller.
    return curriculum.mix(rows,MODE,n=3072,m=1536)


def support(archive):
    with np.load(archive)as z:
        old=[torch.as_tensor(z["design_"+k+"_"+MODE],device="cuda")for k in I.FAMILIES]
    ext=scenes.bank(MODE,1024,"cuda",607847)
    ext.extend([rollout.generate(MODE,1024,"cuda",691847),
                generators.bank(MODE,1024,"cuda",1196003)[1]])
    data=torch.cat([t[:,0]for t in old+ext],0)
    return data[:,:75].contiguous(),data[:,75+I.CORE].contiguous()


def study(archive,folder):
    groups=training(archive)
    for seed in SEEDS:
        sample=None
        for key in CANDIDATES:
            dest=folder/f"{seed}_{key}.pt"
            if not dest.exists():
                net,clock,saved=execute.fit(MODE,"Escape."+key,seed,groups,
                    fixed=STEPS,batch=BATCH,quantum=128,maximum=2*STEPS,limit=25.)
                print("trained",seed,key,clock["used"],clock["parameters"],flush=True)
                with dest.with_suffix(".tmp").open("wb")as fp:
                    torch.save((clock,saved["fixed"]),fp)
                dest.with_suffix(".tmp").replace(dest)
                del net,clock,saved
                gc.collect()
            c,params=torch.load(dest,map_location="cpu",weights_only=True)
            if sample is None:sample=c["draw"]
            assert c["draw"]==sample and c["fixed"]==STEPS and c["seed"]==seed and c["batch"]==BATCH
            del c,params


@torch.no_grad()
def check(archive,folder):
    from . import unify as U
    tx,ty,w,k,g=cases()
    print("cases",len(tx),len(np.unique(g)),flush=True)
    path=folder/"targets.npz"
    if not path.exists():np.savez(path,y=ty.cpu().numpy(),wide=w,band=k,group=g)
    with np.load(path)as z:
        for a,b in zip(("y","wide","band","group"),(ty.cpu().numpy(),w,k,g)):
            assert np.array_equal(z[a],b)
    cx,cy=support(archive)
    print("support",len(cx),flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    bank=laws.make(MODE,"cuda")
    tc=laws.context(tx,bank,batch=32)
    cc=laws.context(cx,bank,batch=32)
    print("laws",time.time(),torch.cuda.max_memory_allocated(),flush=True)
    del bank
    torch.cuda.empty_cache()
    for seed in SEEDS:
        for key in CANDIDATES:
            name=f"{seed}_{key}"
            dest=folder/(name+".npz")
            if dest.exists():continue
            meta,state=torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True)
            net=interface.build(MODE,"Escape."+key,None)[0]
            net.load_state_dict(state,strict=True)
            net=net.cuda().eval()
            f=stage.fields(net,cx)[2]
            h=stage.fields(net,tx)[2]
            predictions={"network":h[0].cpu().numpy()}
            for style in ACTIONS:
                lib=U.fit(f,cc,cy,style)
                def one(sl):
                    return U.transfer(subset(h,sl),subset(tc,sl),lib,style)[0]
                y=torch.cat([one(slice(i,i+384))for i in range(0,len(tx),384)])
                predictions[style]=y.cpu().numpy()
                assert torch.isfinite(y).all()
            with dest.with_suffix(".part").open("wb")as fp:np.savez(fp,**predictions)
            dest.with_suffix(".part").replace(dest)
            print("predicted",name,time.time(),flush=True)


if __name__=="__main__":
    archive,folder=map(Path,sys.argv[1:])
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True,parents=True)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    study(archive,folder)
    with curriculum.exact():check(archive,folder)
