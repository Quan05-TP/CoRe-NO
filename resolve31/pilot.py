"""Development on synthetic data only, with whole simulations held out."""
from pathlib import Path
import sys,gc,time
import torch
import numpy as np
from escape30 import localcheck as B,rollout,scenes,curriculum
from . import learn,stokes,scatter
from continuum25 import intake as I

SEEDS=(317117,317123,317141)
MODE=learn.MODE


def thermal(n,seed):
    return rollout.generate(MODE,n,"cuda",seed)


def cached(folder,label,create):
    f=folder/(label+".npy")
    if not f.exists():
        v=create()
        with f.with_suffix(".part").open("wb")as fp:np.save(fp,v.cpu().numpy())
        f.with_suffix(".part").replace(f)
    return torch.as_tensor(np.load(f),device="cuda")


def fitting(archive,folder):
    with np.load(archive)as z:
        base=[torch.as_tensor(z["study_"+k+"_"+MODE],device="cuda")for k in I.FAMILIES]
    with curriculum.exact():
        sc=cached(folder,"acou3120771",lambda:scatter.generate(MODE,4096,"cuda",3120771))
        ad=cached(folder,"conv3191404",lambda:thermal(4096,3191404))
        st=cached(folder,"stokes3142121",lambda:stokes.generate(MODE,8192,"cuda",3142121))
        a=scenes.bank(MODE,1024,"cuda",3197781)
        # Keep comparable source diversity at pilot scale by extending
        # the older streams with multiple copies of their starts.
        data=[x.repeat(4,1,1)for x in base]
        data=learn.populate(data,sc,ad,st,a)
    return data


def study(archive,folder,keys,seeds,steps=8192,batch=20):
    data=fitting(archive,folder)
    for seed in seeds:
        check=None
        for k in keys:
            path=folder/f"{seed}_{k}.pt"
            if not path.exists():
                net,r,states=learn.fit(k,seed,data,fixed=steps,batch=batch,
                                    quantum=128,maximum=steps*2,limit=22.)
                print("trained",seed,k,r["parameters"],r['used'],flush=True)
                with path.with_suffix(".part").open("wb")as fp:
                    torch.save((r,states["fixed"]),fp)
                path.with_suffix(".part").replace(path)
                del net,r,states
                gc.collect()
            r,z=torch.load(path,map_location="cpu",weights_only=True)
            if check is None:check=r["draw"]
            assert check==r["draw"] and r["fixed"]==steps and r["batch"]==batch
            del r,z


def restore(folder,seed,key):
    r,z=torch.load(folder/f"{seed}_{key}.pt",map_location="cpu",weights_only=True)
    net=learn.model(key)[0]
    net.load_state_dict(z,strict=True)
    return net.cuda().eval()


def cases(folder):
    f=folder/'questions.npz'
    if not f.exists():
        x,y,grid,kind,run=B.cases()
        st=cached(folder,'stokes3142023',lambda:stokes.generate(MODE,2048,"cuda",3142023,grid=(64,54)))
        rest=st.flatten(0,1)
        x=torch.cat((x,rest[:,:75]))
        y=torch.cat((y,rest[:,75+I.CORE]))
        grid=np.r_[grid,np.full(len(rest),4)]
        kind=np.r_[kind,np.repeat(np.arange(8),1024)]
        run=np.r_[run,run.max()+1+np.repeat(np.arange(len(st)),4)]
        with f.with_suffix(".part").open("wb")as fp:
            np.savez(fp,x=x.cpu().numpy(),y=y.cpu().numpy(),grid=grid,kind=kind,run=run)
        f.with_suffix(".part").replace(f)
    with np.load(f)as z:
        return tuple(torch.as_tensor(z[k],device="cuda")for k in ("x","y","grid","kind","run"))


@torch.no_grad()
def predict(folder,seed,key):
    with curriculum.exact():
        x,y,grid,kind,run=cases(folder)
        net=restore(folder,seed,key)
        results=[]
        for t in x.split(384):
            p=net.forecast(t)[0][:,I.CORE]
            g=net.directional(t)[0] if hasattr(net,"directional") else p*0.
            results.append(torch.cat([p,g],1))
        p,g=torch.cat(results,0).chunk(2,1)
        score=[]
        for j in range(5):
            idx=grid==j
            fn=lambda t:t[idx].norm(dim=-1)
            skill=1.-fn(p-y).mean()/fn(y).mean()
            cosine=torch.nn.functional.cosine_similarity
            score.extend([round(float(v),4)for v in (100*skill,cosine(p[idx],y[idx]).mean(),cosine(g[idx],y[idx]).mean())])
        print("skill",seed,key,score,flush=True)
        f=folder/f"{seed}_{key}.npz"
        if not f.exists():
            with f.open("xb")as fp:np.savez(fp,p=p.cpu().numpy(),g=g.cpu().numpy())


def run(archive,folder,keys,seeds=SEEDS):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    folder.mkdir(parents=True,exist_ok=True)
    data=fitting(archive,folder)
    print('data',time.time(),flush=True)
    del data
    for seed in seeds:
        for key in keys:
            study(archive,folder,[key],[seed])
            predict(folder,seed,key)
            gc.collect()


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
