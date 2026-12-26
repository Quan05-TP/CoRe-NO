"""Check initial-field byte hashes of the earlier releases. Save counts only."""
import json
from pathlib import Path
from design43 import records as R
import numpy as np


def evidence(pressure,development,archives):
    meta=R.read(pressure)
    assert meta["archive"]=="Pressure" and meta["rows"]==4096
    panels={}
    held=set()
    known=set()
    records=[]
    for k,d in meta["index"].items():
        assert k in ("Wave-Layer","Wave-Gauss")
        ids=d["initial"]
        assert len(set(ids))==len(ids)==128
        panels[k]=len(ids)
        held.update(ids)
    for base in archives:
        for label in panels:
            p=base/label/"proof"
            hist={}
            for f in sorted(p.glob("*.json")):
                q=R.read(f)
                digest=R.digest(q["initial"])
                i=q["global_id"]
                assert not 3504<=i<3632 and i not in hist
                hist[i]=digest
            assert hist
            records.append((label,min(hist),max(hist),len(hist),R.pin(sorted(hist.items()))))
            known.update(hist.values())
    for k in panels:
        folder=development/k/"training"
        starts=[]
        for f in folder.glob("*.npz"):
            with np.load(f,allow_pickle=False)as vals:starts.append(R.digest(str(vals["initial"].item())))
        assert len(starts)==128
        known.update(starts)
        records.append((k,0,127,len(starts),R.pin(sorted(starts))))
    out=dict(new=panels,unique_new=len(held),prior=len(known),shared=len(held&known),
             history=sorted(records),input=meta["inputs"])
    assert len(held)==256 and not held&known
    return out


if __name__=="__main__":
    import sys
    a,b,c,*rest=map(Path,sys.argv[1:])
    result=evidence(a,b,rest)
    print(result["prior"],result["unique_new"],result["shared"])
    R.put(c,R.encode(result)+b"\n")
