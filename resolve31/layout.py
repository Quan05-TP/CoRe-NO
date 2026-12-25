"""Blind observation layout and metadata strictly reserved for scoring."""
from pathlib import Path
import json
import zipfile
import numpy as np
from escape30 import plan as Z

Y,P=Z.Y,Z.P
H,I,R,Q=P.H,P.I,P.R,P.Q
WEIGHTS=Z.WEIGHTS
OLD="c70265a2b788cb582aa692daa0df35c1960ae24bff933825cf1f74a30799a1f4"
MODE=Z.MODE
PANELS=("Wave-Layer","Wave-Gauss","Periodic","Devito","Mantle1","Mantle2","Viking","Marmousi","Overthrust","Silicon","Cooling","Mix")
LENGTHS=(256,256,264,328,873,927,144,144,576,576,108,120)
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
for p in ("Viking","Marmousi","Overthrust"):
    ids=np.arange(N)[CUT[p]].reshape(-1,3,2,2)
    for i,b in enumerate(("6","12","25")):
        GROUPS[p+"Band"+b]=ids[:,i,:,:].ravel()
    for i,w in enumerate(("120","200")):
        GROUPS[p+"Width"+w]=ids[:,:,:,i].ravel()
for p,step in (("Silicon",5),("Cooling",4),("Mix",3)):
    s=CUT[p]
    for i,k in enumerate((2 if p=="Silicon" else 1,step)):
        GROUPS[p+"Stride"+str(k)]=slice(s.start+i,s.stop,2)
ORDER=np.random.RandomState(31261225).permutation(N)
UNITS=Z.UNITS
RESTORE=np.concatenate([np.argsort(ORDER)+N*i for i in range(len(UNITS))])
COUNT=len(RESTORE)
RECORD="all_predictions31.json"
TRACES=Z.TRACES


def geometry():
    assert N==4572 and COUNT==13716 and len(GROUPS)==49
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
    return Q.masked(root/"external31", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external31"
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
    geometry()
    return I.tag(x)
