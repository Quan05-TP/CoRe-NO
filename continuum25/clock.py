"""Verify the snapshot itself, in addition to its adjacent record."""
from concurrent.futures import ThreadPoolExecutor
from struct import unpack
from pathlib import Path
from . import collision as C
import numpy as np
import sys


def verify(root,n):
    keep=root/"collision"
    def row(i):
        rec=[]
        for t in C.TIMES:
            f=keep/str(i)/f"clock{t}.bin"
            if not f.is_file():
                C.put(f,C.get(i,C.START+t*C.RECORD,8))
            rec.append(unpack(">d",f.read_bytes())[0])
        print("verified record",i,flush=True)
        return rec
    with ThreadPoolExecutor(n)as pool:
        z=np.asarray(list(pool.map(row,C.IDS)))
    proof=C.A.doc(root/"extra"/"collision.json")
    adj=np.array([k["next_stamp"]for k in proof["proof"]])
    delta=z-.5*np.array(C.TIMES)
    assert np.all(z<adj) and np.all(np.diff(z,axis=1)>0.) and np.max(np.abs(delta))<=.5
    ledger=root/"extra"/"collision_times.json"
    C.write(ledger,dict(source=C.sha((root/"extra"/"collision.json").read_bytes()),
                        runs=C.IDS,indices=C.TIMES,times=z.tolist()))
    print(C.sha(ledger.read_bytes()),delta.min(),delta.max(),np.ptp(z,axis=0).max())
    dt=np.diff(z.reshape(23,3,15),axis=-1)
    print(dt.min(),dt.max(),(adj-z).min(),(adj-z).max())


if __name__=="__main__":
    verify(Path(sys.argv[1]),int(sys.argv[2]))
