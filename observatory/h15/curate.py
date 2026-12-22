"""Curator only: remove all unlicensed inputs and isolate the response files."""
from pathlib import Path
import json,sys
import numpy as np
from ident.panels import coarsen
from ident.crossfield import _exterior
from .ranges import read,write,npfile,sha
from . import rbc,acoustic,layout

def put(root,name,x,y,group,block,initial,source):
    dest=root/"export"
    group=np.array(group)
    n=len(group)
    if (x.shape!=(n,len(layout.LAGS),len(layout.SITES)) or y.shape!=(n,16)
            or len(set(group))!=n or len(block)!=n or len(initial)!=n):
        raise ValueError("curated arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("finite values required")
    blind=name in ("Acoustic","MoreWave","RB","FreshRB","MoreRB")
    if blind:
        npfile(root/"answers"/(name+".npz"),group=group,y=y.astype("f4"))
    npfile(dest/(name+".npz"),x=x.astype("f4"),group=group,block=np.array(block),
           **({} if blind else {"y":y.astype("f4")}))
    write(root/"audit"/(name+".json"),dict(group=group.tolist(),initial=initial,source=source,
          unique_initial=len(set(initial)),sha256=sha((dest/(name+".npz")).read_bytes()),
          response=sha((root/"answers"/(name+".npz")).read_bytes()) if blind else None))

def pick(x):
    return x[:,40-np.array(layout.LAGS)][:,:,layout.SITES[:,0],layout.SITES[:,1]]

def deep(y):
    return np.diff(y.reshape(-1,2,10,10),axis=1)[:,:,3:7,3:7].reshape(-1,16)

def convection(root,part='test'):
    initial,groups,blocks,xs,ys,audit=[],[],[],[],[],[]
    for ra in rbc.RA:
        base=root/"rbc"/"frames"/part/str(ra)
        # Raw [T,u,w,...], frame-cache [w,T,u] with x first.
        initial.extend(sha(a.tobytes())for a in read(base/"0.npz")["data"])
        x,y=[],[]
        for i in range(1,44):
            z=read(base/f"{i}.npz")
            if int(z["t"])!=459+i:raise ValueError("clock")
            audit.append([ra,int(z["t"]),int(z["start"]),int(z["size"]),str(z["sha"])])
            a=z["data"][:,1]
            if i<=41:
                x.append(_exterior(a))
            else:
                y.append(coarsen(a)[:,8:12,8:12])
        off={"train":40,"dev":21,"extra":31}.get(part,0)
        groups.extend(f"{part}/{ra}/{i+off}"for i in range(len(a)))
        blocks.extend([ra]*len(a))
        xs.append(pick(np.stack(x,1)))
        ys.append((y[1]-y[0]).reshape(len(a),16))
    inds=np.array(initial).reshape(7,-1)
    if np.any(inds!=inds[0]) or len(set(initial))!=inds.shape[1]:
        raise ValueError("unexpected initial-condition clusters")
    if part!="test":
        other=json.loads((root/"audit"/"RB.json").read_bytes())["initial"]
        if set(other)&set(initial):
            raise ValueError("overlap in split "+part+"; do not export")
        if part in ("dev","extra"):
            fresh=json.loads((root/"audit"/"FreshRB.json").read_bytes())["initial"]
            if set(fresh)&set(initial):raise ValueError("holdout leakage")
        if part=="extra":
            dev=json.loads((root/"audit"/"oldDev.json").read_bytes())["initial"]
            if set(dev)&set(initial):raise ValueError("development leakage")
    put(root,{"test":"RB","val":"valRB","train":"FreshRB","dev":"oldDev","extra":"MoreRB"}[part],np.concatenate(xs),np.concatenate(ys),
        groups,blocks,initial,audit)

def wave(root,previous,supplement=False):
    initial,groups,blocks,xs,ys,audit=[],[],[],[],[],[]
    for row in acoustic.selection(supplement):
        name=row["group"]
        folder=root/"acoustic"/"parts"/name
        initial.append(str(read(folder/"0.0.npz")["initial"]))
        parts=[read(folder/f"0.{k}.npz")for k in range(10,53,6)]
        groups.append(name)
        blocks.append(row["family"])
        audit.append([[int(r["offset"]),int(r["size"]),str(r["raw"])] for r in parts])
        xs.append(pick(np.concatenate([p["x"] for p in parts])[:,0][None]))
        ys.append(deep(np.concatenate([p["y"]for p in parts])))
    past=json.loads((previous/"acoustic"/"initial.json").read_bytes())["records"]
    prev={r["sha256"]for r in past}
    if supplement:prev.update(json.loads((root/"audit"/"Acoustic.json").read_bytes())["initial"])
    if len(set(initial))!=(272 if supplement else 128) or set(initial)&prev:
        raise ValueError("reuse of startup pressure")
    put(root,"MoreWave"if supplement else "Acoustic",np.concatenate(xs),np.concatenate(ys),groups,blocks,initial,audit)


def historical(root,previous):
    for name,desc in (("Acoustic","acoustic"),("RB","convection")):
        folder=previous/desc
        rows=[]
        for split in ["train","val","cal","test"]:
            data=read(folder/(split+".npz"))
            if "y" not in data:
                ans=read(folder/"labels"/(split+".npz"))
                assert np.array_equal(ans["group"],data["group"])
                data["y"]=ans["y"]
            rows.append(data)
        d={k:np.concatenate([r[k]for r in rows])for k in ("x","y","group","block")}
        z=np.full((len(d["x"]),len(layout.LAGS),len(layout.SITES)),np.nan,"f4")
        idx=[layout.LAGS.index(k)for k in (40,32,24,16,8,7,6,5,4,3,2,1,0)]
        z[:,idx]=d["x"][:,:,0][:,:,layout.SITES[:,0],layout.SITES[:,1]]
        npfile(root/"export"/("old"+name+".npz"),x=z,group=d["group"],block=d["block"],y=deep(d["y"]))

if __name__=="__main__":
    root,previous=map(Path,sys.argv[1:3])
    for command in sys.argv[3:]:
        if command=="old":historical(root,previous)
        elif command=="Acoustic":wave(root,previous)
        elif command=="MoreWave":wave(root,previous,True)
        elif command=="RB":convection(root)
        elif command=="FreshRB":convection(root,"train")
        elif command=="MoreRB":convection(root,"extra")
        elif command=="oldDev":convection(root,"dev")
        elif command=="valRB":convection(root,"val")
        else:raise ValueError(command)
        print("curated",command,flush=True)
    a,b=[root/"audit"/(name+".json")for name in ("RB","valRB")]
    if a.exists() and b.exists():
        if set(json.loads(a.read_bytes())["initial"])&set(json.loads(b.read_bytes())["initial"]):
            raise ValueError("validation/test overlap")
        print("disjoint initial conditions",flush=True)
