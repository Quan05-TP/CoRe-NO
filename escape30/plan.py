"""Blind observation layout and metadata strictly reserved for scoring."""
from pathlib import Path
import json
import zipfile
import numpy as np
from inverse29 import plan as Z

Y,P=Z.Y,Z.P
H,I,R,Q=P.H,P.I,P.R,P.Q
WEIGHTS=Z.WEIGHTS
OLD="230ffddfa96769550e5d2ff7c9c8ac4736d795779649a2ccddad7a74e7f45788"
MODE=Z.MODE
PANELS=("Wave-Layer","Wave-Gauss","Periodic","Devito","Mantle1","Mantle2","AFiD","Cube")
LENGTHS=(384,384,528,328,108,225,25,64)
N=sum(LENGTHS)
CUT={k:slice(sum(LENGTHS[:j]),sum(LENGTHS[:j+1])) for j,k in enumerate(PANELS)}
GROUPS=dict(CUT)
for j,name in enumerate(("HighSmall","HighLarge","LowSmall","LowLarge")):
    GROUPS["Devito"+name]=slice(CUT["Devito"].start+j,CUT["Devito"].stop,4)
for p in ("Mantle1","Mantle2"):
    s=CUT[p]
    for j,r in enumerate(("05","10","15")):
        GROUPS[p+"Step"+r]=slice(s.start+j,s.stop,3)
        GROUPS[p+"Age"+str(j)]=(np.arange(s.start,s.stop).reshape(-1,3,3)[:,j,:]).ravel()
for p,ns in (("AFiD",(14,7,4)),("Cube",(32,32))):
    for j,n in enumerate(ns):
        b=CUT[p].start+sum(ns[:j])
        GROUPS[p+("Step"+str(j+1)if p=="AFiD"else ("XZ","XY")[j])]=slice(b,b+n)
ORDER=np.random.RandomState(30261225).permutation(N)
UNITS=Z.UNITS
RESTORE=np.concatenate([np.argsort(ORDER)+N*i for i in range(len(UNITS))])
COUNT=len(RESTORE)
RECORD="all_predictions30.json"
TRACES=Z.TRACES


def check():
    assert N==2046 and COUNT==6138 and len(GROUPS)==29
    assert len(np.unique(ORDER))==N
    assert np.array_equal(ORDER[RESTORE[:N]],np.arange(N))
    groups=np.arange(N)
    for k,v in GROUPS.items():
        assert len(groups[v])>0 and len(groups[v])==len(set(groups[v]))
    assert np.array_equal(np.concatenate([groups[v]for v in CUT.values()]),groups)


def transform(x):
    assert x.shape==(N,75) and x.dtype==np.float32 and np.isfinite(x).all()
    return np.vstack([np.asarray(x*a+b,dtype="f4") for a,b in UNITS])


def matrix(root, pin):
    return Q.masked(root/"external30", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external30"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == [MODE+".npy", "locked.json"]
        assert z.testzip() is None
        for key in z.namelist():
            f = folder/key
            b = z.read(key)
            if not f.exists():
                with f.open("xb") as fp:
                    fp.write(b)
            assert f.read_bytes() == b
    x = matrix(root, pin)
    assert I.tag(x) == json.loads((folder/"locked.json").read_bytes())["arrays"][MODE]["array"]
    check()
    return I.tag(x)
