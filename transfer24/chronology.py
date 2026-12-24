"""Common time perturbation test, applied only to the stored exterior fit."""
from pathlib import Path
import sys,time,json
import numpy as np
from . import receipts as A, supplement as S, timestamps as J
F = A.F


def packet(x,v,mode):
    ok = v["accept"]
    if not ok.any():
        return {}
    rows = v["trial"][ok[v["index"]]]
    if len(rows)!=ok.sum():
        raise ValueError("branch")
    h = J.fit(x[ok],rows,mode)
    if not np.allclose(h["Uniform"],v["action_Clock"],atol=1.e-13,rtol=1.e-10):
        raise ArithmeticError("clock comparison")
    if any(not np.isfinite(a).all()for a in h.values()):
        raise FloatingPointError("time path")
    return h


def entries(root,mode):
    out = root/"chronology"/mode
    where = root/"expanded"/mode
    if F.sha(where/"manifest.json")!=A.PINS[mode][1]:
        raise ValueError("expanded")
    entries = json.loads((where/"manifest.json").read_bytes())["ledger"]
    n = 0
    for j,(start,x,r,c,f) in enumerate(F.batches(root,mode,A.INPUT)):
        source = where/f.name
        v,cost = S.read(source,x,f)
        if entries[j]!=[f.name,F.sha(source),cost]:
            raise ValueError(source)
        yield x,v,out/f.name,F.sha(source)
        n += 1
    if n!=len(entries):
        raise ValueError("count")


def read(target,hash_,v):
    with np.load(target,allow_pickle=False)as h:
        if str(h["source"])!=hash_:
            raise ValueError("source")
        a = {k:h[k]for k in h.files if h[k].ndim>0}
        if any(len(y)!=v["accept"].sum() for y in a.values()) or bool(a)!=v["accept"].any():
            raise ValueError("alignment")
        return a,float(h["cpu"])


def run(root,mode):
    where = root/"chronology"/mode
    where.mkdir(parents=True,exist_ok=True)
    doc = []
    for j,(x,v,path,digest) in enumerate(entries(root,mode)):
        if not path.exists():
            t = time.process_time()
            a = packet(x,v,mode)
            cpu = time.process_time()-t
            part = path.with_suffix(".part.npz")
            np.savez(part,source=digest,cpu=cpu,**a)
            part.replace(path)
        a,cost = read(path,digest,v)
        doc.append([path.name,F.sha(path),cost])
    out = where/"manifest.json"
    result = dict(ledger=doc,source=A.PINS[mode][1])
    if out.exists() and json.loads(out.read_bytes())!=result:
        raise ValueError("changed")
    out.write_bytes((json.dumps(result,indent=1,sort_keys=True)+"\n").encode())
    print(mode,F.sha(out),sum(k[2]for k in doc),flush=True)


if __name__=="__main__":
    home = Path(sys.argv[1])
    A.check(home)
    for m in F.B.MODES:
        run(home,m)
