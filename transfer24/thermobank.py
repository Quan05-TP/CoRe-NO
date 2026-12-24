"""Precompute source-only thermal reader controls and receipts."""
from pathlib import Path
from hashlib import sha256
import json,sys
from . import frames as F
G,B,S = F.G,F.B,F.S


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def line(root,m,index):
    files = []
    h = root/"comparators"/m
    def add(d,names):
        for n in names:
            f = d/(n+".npz")
            files.append([str(f.relative_to(root).as_posix()),sha(f)])
    add(h,("model","cal"))
    add(h/("heat"+str(index)),("model","cal"))
    for k in S.P.ARMS:
        f = S.P.location(root,m,index,k)
        files.append([str(f.relative_to(root).as_posix()),sha(f)])
    return files


def one(root,m,index):
    (wave,heat), = F.packets(root,m,index,("cal",))
    if len(heat[2])!=1792 or len(wave[2])!=384:
        raise ValueError("calibration data")
    p = root/"comparators"/m/("heat"+str(index))
    model,cpu = G.load(p/"model.npz")
    _,infer = G.load(p/"cal.npz")
    if tuple(model["theta"])!=F.R.HEAT:
        raise ValueError("arm alignment")
    print(m,index,round(cpu,3),round(infer,3),flush=True)


def seal(root):
    h = root/"comparators"/"registry.json"
    data = {m:[line(root,m,j)for j in range(8)]for m in B.MODES}
    if h.exists() and json.loads(h.read_bytes())!=data:
        raise ValueError("source snapshot changed")
    h.write_bytes((json.dumps(data,indent=1,sort_keys=True)+"\n").encode())
    print("binding",sha(h),flush=True)


if __name__=="__main__":
    base = Path(sys.argv[1])
    if sys.argv[2]=="seal":
        seal(base)
    else:
        for j in map(int,sys.argv[2:]):
            for m in B.MODES:
                one(base,m,j)
