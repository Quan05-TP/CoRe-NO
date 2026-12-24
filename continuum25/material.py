"""Read all supervision for calibration, produce only histories for deployment.

Curator exports from NumPy on the storage node. The sequestered output
goes into a separate directory, unavailable to the forecast interface.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
import sys,os,json
from . import handoff as H,packed as L
I=H.I
NFILE=576
NROWS=16*NFILE
SIZE=3*NROWS
NTRAIN=24*8*32*4
EXTRA="5e9e3c721245e0cc1011d099e9c754e4ced722046ab4019b0179a6ffe9690aa4"


def shuffled():
    return np.random.default_rng(20756527).permutation(SIZE)


def blocks():
    return [(i,d)for i in range(1464,1536)for d in range(8)]


def level(j,d):
    return (j+d//2)%4


def cal(home,mode):
    parts=[]
    ledger=[]
    for family in I.FAMILIES:
        rows=[]
        for a,r in L.batches(home,"cal",family,mode,True):
            assert (r["start"],r["end"])==(1440,1464)
            u=a.reshape(24,-1,4,235)[:,:32]
            rows.append(np.ascontiguousarray(u).reshape(-1,235))
            ledger.append(r["digest"])
        parts.append(np.concatenate(rows))
        assert parts[-1].shape==(NTRAIN,235)
    data=np.concatenate(parts)
    return (np.ascontiguousarray(data[:,:75]),np.ascontiguousarray(data[:,75:]),
            sha256("".join(ledger).encode()).hexdigest())


def sequester(home):
    dest=home/"deployment25"
    held=home/"curator25"
    held.mkdir(exist_ok=True,parents=True)
    dest.mkdir(exist_ok=True,parents=True)
    x=np.empty((2,SIZE,75),np.float32)
    y=np.empty((SIZE,160),np.float32)
    g=I.sites()
    pairs=I.arrays()
    cols=np.stack([pairs[k]for k in H.MODES])
    labels=[]
    z=0
    for family in I.FAMILIES:
        for j,(i,d)in enumerate(blocks()):
            a=I.piece(home/"bank",family,d,i,g)
            labels.append((family,i,d,I.source(family,d,i),I.tag(a)))
            # Flatten order for plume is (start, age, member).
            w=a[:4].reshape(16,-1)
            x[:,z:z+16]=w[:,cols].transpose(1,0,2)
            y[z:z+16]=w[:,-160:]
            z+=16
            if j%144==143:
                print("verified",family,j+1,z,flush=True)
    assert z==SIZE and np.array_equal(x[0,:,:16],x[1,:,:16])
    assert (np.isfinite(x).all()and np.isfinite(y).all()and len(set(v[3]for v in labels))==len(labels))
    def npy(f,v):
        if not f.exists():
            with f.open("xb")as stream:
                np.save(stream,v,allow_pickle=False)
        a=np.load(f,allow_pickle=False)
        if not np.array_equal(a,v):
            raise ValueError("old material")
        return dict(file=H.checksum(f),array=I.tag(a))
    tag=H.receipt(held/"sources.json",dict(rows=labels))
    proof=npy(held/"truth.npy",y)
    arrays={}
    for h,m in enumerate(H.MODES):
        a=np.ascontiguousarray(x[h,shuffled()])
        arrays[m]=npy(dest/(m+".npy"),a)
    receipt=dict(names=I.FAMILIES,block=NFILE,size=SIZE,source=tag,reference=proof,arrays=arrays)
    print("committed",H.receipt(dest/"closed.json",receipt),flush=True)


def masked(folder,mode,pin):
    f=folder/"closed.json"
    if H.checksum(f)!=pin:
        raise ValueError("sealed interventions")
    info=json.loads(f.read_bytes())
    a=folder/(mode+".npy")
    x=np.load(a,allow_pickle=False)
    assert x.shape==(SIZE,75)and x.dtype==np.float32
    assert info["arrays"][mode]==dict(file=H.checksum(a),array=I.tag(x))
    assert np.isfinite(x).all()
    return x


def inputs(external,history,mode,pin):
    return np.concatenate([H.join(external,mode,EXTRA),masked(history,mode,pin)])


if __name__=="__main__":
    sequester(Path(sys.argv[1]))
