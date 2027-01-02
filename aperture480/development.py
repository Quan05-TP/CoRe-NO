"""Validate artifact hashes and publish group-level development results only."""
from pathlib import Path
import sys,time,json,csv,hashlib,io
import numpy as np

def checksum(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for c in iter(lambda:fp.read(1<<20),b""):h.update(c)
    return h.hexdigest()

def unique(path,b):
    if path.exists():
        assert b==path.read_bytes()
        return
    with path.open('xb') as f:f.write(b)

def summarize(root):
    rows=[]
    for p in sorted(root.glob("*.json")):
        m=json.loads(p.read_bytes())
        if 'method' not in m:continue
        a=p.with_suffix('.npz')
        assert checksum(a)==m["sha"]
        assert p.stem==m["method"]+"_"+str(m["seed"])
        with np.load(a,allow_pickle=False) as f:
            rel=f["relative"]
            assert np.isfinite(rel).all() and len(rel)==171 and abs(float(rel.mean())-m["relative"])<1.e-6
            assert f["prediction"].shape==(171,16384)
        rows.append(m)
    assert len(rows)==len(set((m["seed"],m["method"]) for m in rows))==24
    assert all(m["steps"]==5600 for m in rows)
    cols=("method","seed","slot","relative","elapsed","setup","inference","peak","parameters","steps","sha")
    s=io.StringIO()
    c=csv.DictWriter(s,fieldnames=cols,extrasaction='ignore',lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
    unique(root/"summary.csv",s.getvalue().encode())
    print(root,checksum(root/"summary.csv"))
    for k in sorted(set(m["method"] for m in rows)):
        selected=[m for m in rows if m["method"]==k]
        assert len(selected)==3
        print(k,'mean',round(np.mean([s['relative']for s in selected]),7),
              'elapsed',round(np.mean([s['elapsed']for s in selected]),2))

if __name__=="__main__":
    for arg in sys.argv[1:]:summarize(Path(arg))
