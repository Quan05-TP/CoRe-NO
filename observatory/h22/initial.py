"""Confirm temperature and tensor order with initial states only.

Check a fresh transfer against the ingested body hashes. Isolated
curator routine. No prediction or future target file is accepted.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys,json
import numpy as np
from ..h15 import ranges as R,rbc

TOTAL=80076042578
URL=rbc.REPO+"/3D/train/ra2500.h5"
SHAPE=(6,32,48,48)

def audit(cube):
    if cube.shape!=SHAPE or not np.isfinite(cube).all():
        raise ValueError("3D geometry")
    profile=1.-(np.arange(32)+.5)/32.
    avg=cube.astype(np.float64).mean((2,3))
    err=np.max(abs(avg-profile),axis=-1)
    close=np.flatnonzero(err<=.012)
    if close.tolist()!=[0]:
        raise ValueError(("temperature index",close))
    return dict(maximum_error=err.tolist(),first=avg[:,0].tolist(),
                last=avg[:,-1].tolist(),global_mean=avg.mean(1).tolist())

def gather(earlier,current):
    inputs=[]
    for folder,low,high in ((earlier,0,23),(current,24,49)):
        dest=folder/"Volume"
        f=dest/"locations"/f"{low}-{high}.json"
        rows=[v for v in json.loads(f.read_bytes())if v[1]==0]
        if [v[0]for v in rows]!=list(range(low,high+1)):raise ValueError("start indices")
        for i,t,pos,n in rows:
            if t!=0 or pos<0 or n<1 or n>2_000_000:raise ValueError("length")
            tile=dest/"tiles"/f"{i}-0.npz"
            with np.load(tile,allow_pickle=False)as z:
                inputs.append((i,pos,n,str(z["pin"]),str(z["start"])))
    if len(set(q[4]for q in inputs))!=len(inputs):raise ValueError("initial state overlap")
    return inputs

def one(row):
    import zlib
    i,pos,n,pin,start=row
    body=R.request(URL,pos,n,TOTAL)[0]
    # Same pin and same bounded decoder as volume.decode, without importing
    # the archived task or any route to future fields.
    if R.sha(body)!=pin:raise ValueError(("ingestion mismatch",i))
    dec=zlib.decompressobj()
    expected=int(4*np.prod(SHAPE))
    raw=dec.decompress(body,expected+1)
    if not dec.eof or dec.unused_data or len(raw)!=expected:raise ValueError("header")
    a=np.frombuffer(raw,dtype="<f4").reshape(SHAPE)
    if R.sha(a[0].tobytes())!=start:raise ValueError(("initial tensor",i))
    return dict(index=i,pin=pin,temperature=start,**audit(a))

def run(earlier,current,output):
    jobs=gather(earlier,current)
    with output.open("x",encoding="utf8")as w, ThreadPoolExecutor(max_workers=3)as pool:
        for row in pool.map(one,jobs):
            w.write(json.dumps(row,allow_nan=False)+"\n")
            w.flush()
            print(row["index"],np.round(row["maximum_error"],5),flush=True)

if __name__=="__main__":run(*map(Path,sys.argv[1:]))
