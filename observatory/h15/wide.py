"""Second source panels with extra distance pairs and two unseen grid sizes."""
import torch,numpy as np,sys
from pathlib import Path
from . import paired,plans,source
from .ranges import npfile,read

def expand(root,previous,names):
    # Exactly the old endpoint. Like curate.py, do not load response files.
    from ident.crossfield import _exterior
    for name in names:
        src=read(root/"export"/(name+".npz"))
        if name in ("oldRB","oldAcoustic"):
            folder=previous/("convection"if name.endswith("RB")else"acoustic")
            x=np.concatenate([read(folder/(split+".npz"))["x"][:,:,0] for split in ("train","val","cal","test")])
            z=np.full((len(x),len(plans.LAGS),len(paired.SITES)),np.nan,"f4")
            ids=[plans.LAGS.index(k)for k in (40,32,24,16,8,7,6,5,4,3,2,1,0)]
            z[:,ids]=x[:,:,paired.SITES[:,0],paired.SITES[:,1]]
        elif name in ("Acoustic","MoreWave"):
            rows=[]
            for key in src["group"]:
                folder=root/"acoustic"/"parts"/str(key)
                # Access x only. Some files also contain a sealed response.
                x=[]
                for k in range(10,51,6):
                    with np.load(folder/f"0.{k}.npz") as f:x.append(f["x"][:,0])
                z0=np.concatenate(x)[40-np.array(plans.LAGS)]
                rows.append(z0[:,paired.SITES[:,0],paired.SITES[:,1]])
            z=np.stack(rows)
        else:
            part={"RB":"test","FreshRB":"train","oldDev":"dev","MoreRB":"extra"}[name]
            from .rbc import RA
            rows=[]
            for ra in RA:
                base=root/"rbc"/"frames"/part/str(ra)
                zs=[]
                for k in plans.LAGS:
                    x=read(base/f"{41-k}.npz")["data"][:,1]
                    zs.append(_exterior(x)[:,paired.SITES[:,0],paired.SITES[:,1]])
                rows.append(np.stack(zs,1))
            z=np.concatenate(rows)
        idx=np.array([np.where((paired.SITES==p).all(1))[0].item()for p in plans.SITES])
        np.testing.assert_allclose(z[:,:,idx],src["x"],atol=2.e-7,rtol=1.e-6,equal_nan=True)
        src["x"]=z.astype("f4")
        npfile(root/"wide"/(name+".npz"),**src)
        print("expanded",name,len(z),flush=True)

def files(root,n,part):
    fs=[]
    for k in range(64):
        stage=("dev" if k%16==0 else "design" if k%16==1 else "cal" if k%16==2 else "fit")
        if stage!=part and part!="all":continue
        for j in range(8):
            fs.append(root/("wide"+n)/f"s{j:02}.{k:04}.npz")
    return fs

def load(root,n,part,device="cuda"):
    if n.startswith("old"):
        with np.load(root/"wide"/(n+".npz"))as d:
            return [torch.as_tensor(d[k],device=device)for k in ("x","y")]
    if n not in source.FAMILIES:raise ValueError("invalid split")
    paths=files(root,n,part)
    total=sum(1024 if n=="wave"else (512 if int(p.stem[4:])<48 else 384)for p in paths)
    x=np.empty((total,len(plans.LAGS),len(paired.SITES)),"f4")
    y=np.empty((total,16),"f4")
    i=0
    for p in paths:
        with np.load(p) as d:
            z=d["x"]
            x[i:i+len(z)]=z
            y[i:i+len(z)]=d["y"]
            if n=="flow" and int(d["background"])!=1:raise ValueError("wrong offset")
            i+=len(z)
    if i!=total:raise ValueError("incomplete panel")
    return list(map(lambda a:torch.as_tensor(a,device=device),(x,y)))

if __name__=="__main__":
    expand(*map(Path,sys.argv[1:3]),sys.argv[3:])
