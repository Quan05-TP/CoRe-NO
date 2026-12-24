"""Common, costed physical hypotheses from one 75-scalar observation.

No source, case index, neighboring traces or response labels enter assess().
The same packet is available to every prediction method. Shared work
must appear in each method's resource accounting.
"""
import json, time, sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from . import allocation as L, paths as P, chart as C, sensitivity as U

B = L.B
CHUNK = 96
SCHEMA = 1


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def blind(home,pin):
    base = home/"blind"
    path = base/"blind.json"
    if sha(path)!=pin:
        raise ValueError("input receipt")
    s = json.loads(path.read_bytes())
    if sha(base/"table.npz")!=s["table"]:
        raise ValueError("input bytes")
    with np.load(base/"table.npz",allow_pickle=False)as z:
        a = z["x"]
        if z.files!=["x"] or a.shape!=(s["n"],124) or not np.isfinite(a).all():
            raise ValueError("exterior table")
    return a


def readout(x,mode):
    if mode not in B.MODES or x.ndim!=2 or x.shape[1]!=124:
        raise ValueError("array")
    q = np.ascontiguousarray(x[:,B.geometry(mode)[1]])
    if not np.array_equal(x[:,:16],q[:,:16]):
        raise ValueError("pilot")
    return q


def clock(x,mode):
    d = C.fit(x,mode)
    y = d["opt"]
    b = d["base"]
    first = b[np.arange(len(y)),b[:,:,0].argmin(1)]
    cov,sv,defect,u = U.local(x.astype(float),y,mode,ratio=.0001,include_defect=True)
    path = C.path(y)
    return dict(first=first,linear=d["linear"],best=y,previous=d["before"],
                paths=path,cov=cov,singular=sv,defect=defect)


def route(thermal,error,evidence):
    # Only an exceptionally small relative error is compelling alone.
    # A weaker match must be supported by the excitation profile.
    margin = evidence[:,3]-np.max(evidence[:,:2],axis=1)
    return np.where(thermal,2,np.where((error<.003)|((error<.085)&(margin>1.5)),1,0))


def assess(x,mode,bank):
    g = L.plan(x,bank)
    n = len(x)
    if not n:
        raise ValueError("empty traces")
    i = np.flatnonzero(~g["thermal"])
    error = np.full(n,np.inf)
    out = dict(**g)
    if len(i):
        r = clock(x[i],mode)
        out.update({"res_"+k:v for k,v in r.items()})
        error[i] = r["best"][:,0]
    j = route(g["thermal"],error,g["scores"])
    w = np.flatnonzero(j==0)
    if len(w):
        v = P.solve(x[w],mode,g["prior"][w])
        out.update({"var_"+k:a for k,a in v.items()})
    if not all(np.isfinite(v).all() for v in out.values()):
        raise FloatingPointError("candidates")
    return dict(branch=j,**out)


def inputs(home,mode,pin):
    x = blind(home,pin)
    return readout(x,mode)


def load(f,q,start,mode):
    with np.load(f,allow_pickle=False)as z:
        if (str(z["input"])!=P.digest(q) or str(z["mode"])!=mode or
            int(z["start"])!=start or int(z["schema"])!=SCHEMA):
            raise ValueError(f)
        record = {k:z[k] for k in z.files if z[k].ndim>0}
        if record["branch"].shape!=(len(q),):
            raise ValueError("misaligned records")
        return record,float(z["cpu"])


def batches(home,mode,pin):
    x = inputs(home,mode,pin)
    base = home/"physics"/mode
    for s in range(0,len(x),CHUNK):
        f = base/f"batch{s:05d}.npz"
        q = x[s:s+CHUNK]
        r,t = load(f,q,s,mode)
        yield s,q,r,t,f


def build(home,mode,pin):
    base = home/"physics"/mode
    base.mkdir(exist_ok=True,parents=True)
    x = inputs(home,mode,pin)
    begin = time.process_time()
    bank = L.training(home,mode)
    choices = [v for use in (True,False)for v in L.choice(x[:,:16],bank,use)]
    seconds = time.process_time()-begin
    file = base/"pilot.npz"
    if file.is_file():
        with np.load(file,allow_pickle=False)as g:
            if str(g["input"])!=P.digest(x[:,:16]) or not all(
                    np.array_equal(g[f"v{i}"],v)for i,v in enumerate(choices)):
                raise ValueError("pilot change")
    else:
        tmp = file.with_suffix(".part.npz")
        np.savez(tmp,**{f"v{i}":v for i,v in enumerate(choices)},
                 input=P.digest(x[:,:16]),cpu=seconds)
        tmp.replace(file)
    tic = time.perf_counter()
    for s in range(0,len(x),CHUNK):
        f = base/f"batch{s:05d}.npz"
        q = x[s:s+CHUNK]
        if f.exists():
            load(f,q,s,mode)
            continue
        start = time.process_time()
        u = assess(q,mode,bank)
        cost = time.process_time()-start
        tmp = f.with_suffix(".part.npz")
        np.savez(tmp,**u,start=s,mode=mode,input=P.digest(q),cpu=cost,schema=SCHEMA)
        tmp.replace(f)
        print("batch",mode,s+len(q),len(x),round(cost,3),round(time.perf_counter()-tic,1),flush=True)
    ledger = [(f.name,sha(f),t)for _,q,r,t,f in batches(home,mode,pin)]
    doc = dict(schema=SCHEMA,input=pin,ledger=ledger,pilot=sha(file))
    path = base/"manifest.json"
    if path.exists() and json.loads(path.read_bytes())!=json.loads(json.dumps(doc)):
        raise ValueError("manifest changed")
    path.write_bytes((json.dumps(doc,sort_keys=True,indent=2)+"\n").encode())
    print("manifest",mode,sha(path),round(sum(v[2] for v in ledger),2),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
