"""Development comparisons under grid & solver changes. No blind labels."""
import torch
import numpy as np
from . import development as D,pilot as P,atlas
from escape30 import laws as L,curriculum,stage


def summary(p,y,grid,metric="skill"):
    means=[]
    for j in sorted(set(grid.cpu().tolist())):
        k=grid==j
        if metric=="skill":z=100.*(1.-(p[k]-y[k]).norm(dim=-1).mean()/y[k].norm(dim=-1).mean())
        elif metric=="cosine":z=L.cosine(p[k],y[k]).mean()
        elif metric=="gain":z=100.*((p[k]-y[k]).norm(dim=-1)<y[k].norm(dim=-1)).double().mean()
        elif metric=="magnitude":z=p[k].norm(dim=-1).mean()/y[k].norm(dim=-1).mean()
        else:raise ValueError(metric)
        means.append(round(float(z),4))
    return means


def read(folder,name):
    x,y,parts=D.read(folder,name)
    path=D.key(folder)/(name+"_numeric.npz")
    with np.load(path)as z:
        b=torch.as_tensor(z["action"],device=x.device)
    return x,y,(*parts,b)


@torch.no_grad()
def store(folder):
    torch.set_num_threads(1)
    with curriculum.exact():
        memory=atlas.prepare(*D.read(folder,"memory"))
        for name in ("fit","cal","evaluate"):
            path=D.key(folder)/(name+"_numeric.npz")
            if not path.exists():
                with np.load(D.key(folder)/(name+".npz"))as f:
                    x=torch.as_tensor(f["x"],device="cuda")
                z=atlas.collect(x,memory)
                D.write(path,action=z)
            print("actions",name,flush=True)


@torch.no_grad()
def compare(folder):
    x,y,h=read(folder,"evaluate")
    grid,band,run=D.read(folder,"question")
    g,per,cycle,shot,rev,flat,sp,col,rig,sc,local,bridge,lock,flag,signal,at=h
    print("sample",len(y),[(v.shape[1],v.dtype)for v in h],flush=True)
    with curriculum.exact():
        net=P.restore(folder,P.SEEDS[0],"DynamicCouple")
        b,_,d=stage.fields(net,x)
        p=d[0].double()
        probes=dict(network=p,shot=shot,initial=sp[:,6:22],ray=sp[:,38:54],back=sp[:,54:70],
                    per=per[:,:16],column=col,profile=sc[:,3:19],edge=local,bridge=bridge,
                    kernel=at[:,16:32],ridge=at[:,:16])
        for k,q in probes.items():
            print(k,summary(q,y,grid),summary(q,y,grid,"magnitude"),summary(q,y,grid,"cosine"))
        for j in sorted(set(grid.tolist())):
            c=grid==j
            t=torch.cat([L.rms(y)/g[:,:1],g[:,2:],sp[:,[0,3,70,71,73]],at[:,32:]],1)
            print("median",j,np.round(t[c].median(0).values.cpu().numpy(),3).tolist())
        for k,q in probes.items():
            if k in ("network","initial","ray","shot","ridge","bridge","column"):
                print(k,"band",summary(q[grid<2],y[grid<2],grid[grid<2]*10+band[grid<2]),flush=True)
