"""Render two strategies on the same six H15 numerical archives.

Single CPU pass per source. No write access to the H15 source directory is
needed. Both input layouts are read from the original arrays. Response and
split order are checked against the original training ledgers.
"""
import sys,os,time,json
from pathlib import Path
import numpy as np
from observatory.h15 import pack,paired,panels,simulate
from observatory.h15.ranges import write,read,sha
from .cases import PLANS

def export(root,old,arch):
    folder=root/"panels"/arch
    folder.mkdir(exist_ok=True,parents=True)
    ledger=folder/"audit.json"
    if ledger.exists():
        r=json.loads(ledger.read_bytes())
        for name in (*PLANS,"meta"):
            if pack.get_digest(folder/(name+".npy"))!=r["digests"][name]:raise ValueError(name)
        return
    receipt=json.loads((old/"source.json").read_bytes())
    truth=old/"panels"/arch/"meta.npy"
    if pack.get_digest(truth)!=receipt["files"][truth.relative_to(old).as_posix()]:
        raise ValueError("corrupt source")
    reference=np.load(truth)
    dest=folder/"meta.npy"
    if not dest.exists():np.save(dest,reference)
    elif not np.array_equal(reference,np.load(dest)):raise ValueError("incompatible")
    length,batch,kind=pack.SETTINGS[arch]
    arrays={name:np.lib.format.open_memmap(folder/(name+".partial"),dtype="f4",mode="w+",
                shape=(len(reference),75))for name in PLANS}
    sel={name:pack.on_grid(pack.layout(name),"wide")for name in PLANS}
    pos=0
    for k in range(length):
        for slot in range(8):
            file=old/arch/f"s{slot:02d}.{k:04d}.npz"
            with np.load(file) as t:
                x=t["x"]
                y=t["y"]
            n=len(y)
            block=reference[pos:pos+n]
            if not np.array_equal(block[:,:16],y)or not np.all(block[:,16:]==[k%16,k,slot]):
                raise ValueError((arch,k,slot))
            z=x.reshape(n,-1)
            if x.shape!=(n,len(paired.LAGS),len(paired.SITES)):raise ValueError("source input")
            for name in PLANS:
                v=z[:,sel[name]]
                if not np.isfinite(v).all():raise ValueError("invalid")
                arrays[name][pos:pos+n]=v
            pos+=n
    if pos!=len(reference):raise ValueError("length")
    for name in PLANS:
        arrays[name].flush()
        del arrays[name]
        (folder/(name+".partial")).replace(folder/(name+".npy"))
    tags={s:pack.get_digest(folder/(s+".npy"))for s in (*PLANS,"meta")}
    shared=PLANS[1]
    if receipt["files"][f"panels/{arch}/{shared}.npy"]!=tags[shared]:
        raise ValueError("second action differs")
    write(ledger,dict(digests=tags,arch=arch,n=pos,counts=receipt["counts"][arch]))
    print("rendered",arch,pos,flush=True)

if __name__=="__main__":
    t=time.monotonic()
    for a in sys.argv[3:]or simulate.MAIN:
        export(Path(sys.argv[1]),Path(sys.argv[2]),a)
    print("ARCHIVE COMPLETE",time.monotonic()-t,flush=True)
