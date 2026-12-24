"""Numpy-only snapshots of model trees. No pickle, no hidden responses."""
from pathlib import Path
import sys,time,json
from hashlib import sha256
import numpy as np
from . import readers as R
L,B = R.L,R.B


def save(target,v):
    arrays = {}
    def node(x):
        if isinstance(x,np.ndarray):
            key = f"a{len(arrays)}"
            if x.dtype.kind not in "iufcbUS":
                raise TypeError(x.dtype)
            arrays[key] = x
            return ["a",key]
        if isinstance(x,dict):
            return ["d",[[key,node(y)]for key,y in x.items()]]
        if isinstance(x,(list,tuple)):
            return ["l"if isinstance(x,list)else"t",[node(y)for y in x]]
        if isinstance(x,np.generic):
            x = x.item()
        if isinstance(x,L.Packet):
            return ["p",node(vars(x))]
        if x is None or type(x)in (str,int,float,bool):
            return ["",x]
        raise TypeError(type(x))
    arrays["index"] = np.asarray(json.dumps(node(v),allow_nan=False))
    target.parent.mkdir(exist_ok=True,parents=True)
    partial = target.with_suffix(".part.npz")
    np.savez(partial,**arrays)
    partial.replace(target)


def load(target):
    with np.load(target,allow_pickle=False)as z:
        def restore(v):
            key,value = v
            if key=="a":
                return z[value]
            if key in ("l","t"):
                a = [restore(y)for y in value]
                return tuple(a)if key=="t"else a
            if key=="d":
                return {k:restore(y)for k,y in value}
            if key=="p":
                return L.Packet(**restore(value))
            if key=="":
                return value
            raise ValueError(key)
        return restore(json.loads(str(z["index"])))


def cache(root,mode):
    base = root/"comparators"/mode
    f = base/"model.npz"
    if not f.exists():
        model = R.fit_wave(root,mode)
        save(f,model)
        del model
    model = load(f)
    if model["mode"]!=mode or tuple(model["theta"])!=R.WAVE:
        raise ValueError("wrong reader")
    print(mode,sha256(f.read_bytes()).hexdigest(),round(model["cpu"],2),flush=True)
    for fold in ("cal","dev","check"):
        out = base/(fold+".npz")
        if not out.exists():
            tick = time.process_time()
            data = R.library(root,mode,fold,model)
            save(out,(data,time.process_time()-tick))
        (p,v,y),cpu = load(out)
        print(fold,len(y),round(cpu,2),sha256(out.read_bytes()).hexdigest(),
              round(B.status(y[:,R.C],v["Resolved"])["gain"],5),flush=True)


if __name__=="__main__":
    for m in sys.argv[2:]or B.MODES:
        cache(Path(sys.argv[1]),m)
