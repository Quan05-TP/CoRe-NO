"""The common simulated heat library.

An unmasked direct regressor, a full profile, a profile resilient to
missing measurements, and a profile that also predicts removed readings.
Save every model, including the direct rival. Each consumer of the
library pays all four training and inference bills.
"""
from pathlib import Path
import sys,time,json
from hashlib import sha256
import numpy as np
from . import instruments as I
B = I.B
MEMBERS = ("Direct","Profile","Drop","Couple")
SEEDS = tuple(387067+12829*k for k in range(8))
STEPS = 12288
CAP = 220.
WIDTH = 160


def save(out,model,arm,seed,j,logs):
    net,mode,mu,sd = model
    temp = out.with_suffix(".part.npz")
    np.savez(temp,mode=mode,arm=arm,seed=seed,j=j,checks=np.array(logs),mu=mu,sd=sd,
             **{f"a{k}":v for k,v in enumerate(net.params)})
    temp.replace(out)


def load(out,mode,arm,seed,steps):
    with np.load(out,allow_pickle=False)as z:
        if (str(z["mode"])!=mode or str(z["arm"])!=arm or int(z["seed"])!=seed
                or z["checks"][-1,0]!=steps or z["checks"][-1,2]>CAP or
                int(z["j"])!=z["checks"][np.argmin(z["checks"][:,1]),0]):
            raise ValueError("fit metadata")
        mu,sd = z["mu"],z["sd"]
        net = I.N.Signal([len(mu)]+[WIDTH]*3+[235],np.random.default_rng(seed))
        w = [z[f"a{k}"]for k in range(len(net.params))]
        if any(a.shape!=b.shape or not np.isfinite(b).all()for a,b in zip(net.params,w)):
            raise ArithmeticError("snapshot")
        net.params = w
        return (net,mode,mu,sd),float(z["checks"][-1,2])


def folder(root,mode,index,steps):
    if mode not in B.MODES or index not in range(len(SEEDS)):
        raise ValueError("library")
    library = "relay" if steps==STEPS else f"development{steps}"
    return root/library/mode/f"trial{index}"


def fit(root,mode,index,steps=STEPS,sources=None):
    path = root/"training"
    base = folder(root,mode,index,steps)
    base.mkdir(exist_ok=True,parents=True)
    if sources is None:
        sources = I.materialize(path,256),I.sample(path,"dev",mode)
    data,dev = sources
    if data.shape!=(2432,100,20,20) or dev[0].shape!=(896,75):
        raise ValueError("simulation bank")
    logs = []
    for a,name in enumerate(MEMBERS):
        seed = SEEDS[index]+961*a
        out = base/f"{name}.npz"
        if not out.exists():
            model,j,checks = I.estimate(data,dev,mode,name,seed,steps,WIDTH,cap=CAP)
            save(out,model,name,seed,j,checks)
        model,cost = load(out,mode,name,seed,steps)
        logs.append([name,seed,cost,sha256(out.read_bytes()).hexdigest()])
        print("library",mode,index,name,round(cost,2),flush=True)
    out = base/"library.json"
    if out.exists() and json.loads(out.read_bytes())!=logs:
        raise ValueError("receipt")
    out.write_bytes((json.dumps(logs,indent=1)+"\n").encode())


def network(root,mode,index,steps=STEPS):
    base = folder(root,mode,index,steps)
    logs = json.loads((base/"library.json").read_bytes())
    learned = {}
    for i,arm in enumerate(MEMBERS):
        name,seed,t,h = logs[i]
        f = base/f"{arm}.npz"
        if name!=arm or seed!=SEEDS[index]+961*i or h!=sha256(f.read_bytes()).hexdigest():
            raise ValueError("model hash")
        u,wall = load(f,mode,name,seed,steps)
        if t!=wall:
            raise ValueError("timing")
        learned[name] = u
    return learned


def predict(nets,x):
    q = {}
    for name,net in nets.items():
        s = I.reconstruct(net,x,"Set" if name=="Couple" else "Orbit")
        if name=="Couple":
            q["held"] = s["held"]
            q["test"] = s["test"]
            s = s["orbit"]
        q[name] = s[...,I.A.CORE] if name=="Direct" else s
    return q


def series(root,mode,index,steps=STEPS):
    train = I.materialize(root/"training",256)
    dev = I.sample(root/"training","dev",mode)
    for i in index:
        fit(root,mode,i,steps,(train,dev))


if __name__=="__main__":
    series(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[4:])),int(sys.argv[3]))
