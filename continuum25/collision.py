"""Curator-only window extraction for MATEY thermal collisions.

Zenodo record 19889471 (CC BY 4.0). Only published variables
theta, hy_theta and the record clock are needed. No solution values
are distributed in the receipt. Partial reads cannot check full MD5.
"""
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
from struct import unpack_from
import numpy as np
from observatory.h15.ranges import request,write,read,sha,npfile,put
from transfer24 import archive as A
from . import intake as I

BASE="https://zenodo.org/records/19889471/files/"
IDS=(0,1,2,3,4,5,7,10,11,12,13,14,15,16,17,20,21,22,23,24,25,26,27)
OFFSETS=(0,340,680)
TIMES=tuple(t+20*j for t in OFFSETS for j in range(15))
TOTAL=2102402888
PAGE=1048576
HEADER="ce793a2846c57544ce23e1f9f9132079100b22bafcbf0cb2b9dff90c4ca98d87"
RECORD=2097160
START=3*PAGE
FIELD=524288
THETA=START+8+3*FIELD
NAME="Collision"
SEED=280907


def schedule():
    assert len(TIMES)==len(set(TIMES))==45 and len(set(IDS))==23
    assert START+RECORD*1001==TOTAL and max(TIMES)<1000
    return np.random.default_rng(SEED).permutation(69)


def get(i,a,n):
    assert i in IDS and 0<=a<a+n<=TOTAL
    return request(BASE+f"output_{i}.nc",a,n,TOTAL)[0]


def header(i):
    h=get(i,0,364)
    if sha(h)!=HEADER or unpack_from(">I",h,280)[0]!=THETA:
        raise ValueError("format")
    b=get(i,2*PAGE,2048)
    base=np.frombuffer(b,dtype=">f8")
    if not np.allclose(base,300.,rtol=0.,atol=1.e-6):
        raise ValueError("hydrostatic")
    return base,sha(b)


def cells():
    k=((np.arange(256)+.5)*20/256).astype(int)
    p=np.eye(20)[k].T
    assert np.array_equal(k//5,np.arange(256)//64)
    return p/p.sum(1,keepdims=True)


def collect(root,n=4):
    dest=root/"collision"
    p=cells()
    schedule()
    def run(i):
        hydro,h=header(i)
        path=dest/str(i)
        for t in TIMES:
            f=path/f"{t}.npz"
            if f.exists():
                d=read(f)
                assert int(d["t"])==t and int(d["run"])==i and str(d["base"])==h
                assert str(d["projected"])==I.tag(d["v"]) and d["v"].shape==(20,20)
                continue
            b=get(i,THETA+RECORD*t,FIELD+8)
            # Next time stamp is immediately after the temperature field.
            clock=unpack_from(">d",b,FIELD)[0]
            if abs(clock-.5*(t+1))>.5:
                raise ValueError(("timestamp",i,t,clock))
            x=np.frombuffer(b,dtype=">f8",count=256*256).reshape(256,256).T
            if not np.isfinite(x).all():
                raise ValueError("nonfinite")
            if t==0:
                a=x.copy()
                a[64:192,64:192]=0.
                if not(a[:,:128].max()>0. and a[:,128:].min()<0. and
                       a.max()==a[:,:128].max()and a.min()==a[:,128:].min()):
                    raise ValueError(("plate order",i))
            v=np.ascontiguousarray(.5+(p@(x+(hydro-300.))@p.T)/50.,dtype="<f4")
            npfile(f,v=v,t=t,run=i,base=h,projected=I.tag(v),member=sha(b),next_clock=clock)
        print("collected",i,len(TIMES),flush=True)
    with ThreadPoolExecutor(n)as pool:
        for _ in pool.map(run,IDS):
            pass


def release(root):
    order=schedule()
    pos=I.sites()
    ix,iz,dt=pos.T
    xs=[]
    hashes=[]
    clock=[]
    for j,i in enumerate(IDS):
        pieces=[read(root/"collision"/str(i)/f"{t}.npz")for t in TIMES]
        for t,f in zip(TIMES,pieces):
            assert int(f["t"])==t and int(f["run"])==i and I.tag(f["v"])==str(f["projected"])
        stamps=np.array([float(q["next_clock"])for q in pieces])
        delta=stamps-(np.asarray(TIMES)+1)*.5
        assert np.max(np.abs(delta))<=.5 and np.all(np.diff(stamps)>0.)
        clock.extend(delta)
        frames=np.stack([q['v']for q in pieces]).reshape(3,15,20,20)
        x,y=A.masked(frames)
        h=frames[:,:13].copy()
        h[:,:,5:15,5:15]=0.
        w=np.ascontiguousarray(h[:,12+dt,ix,iz])
        assert np.array_equal(w[:,:124],x)
        A.save(root/"sealed",NAME,j,x,y,id=i,exterior=I.tag(w),origin=I.tag(h[0,0]),
               hydro=str(pieces[0]["base"]),members=[str(s["member"])for s in pieces],
               next_stamp=stamps.tolist())
        hashes.append(A.doc(root/"sealed"/NAME/"proof"/f"{j}.json"))
        xs.append(w)
    a=np.concatenate(xs)[order]
    assert a.shape==(69,813)and np.isfinite(a).all()
    n=len({x["origin"]for x in hashes})
    if n!=len(IDS):
        print("merged units required",n)
    signatures={}
    import io
    directory=root/"extra"
    for m,idx in I.arrays().items():
        x=np.ascontiguousarray(a[:,idx])
        g=io.BytesIO()
        np.save(g,x,allow_pickle=False)
        put(directory/(m+".npy"),g.getvalue())
        signatures[m]=dict(array=I.tag(x),positions=I.tag(idx),file=sha(g.getvalue()))
    ledger=directory/"collision.json"
    write(ledger,dict(arrays=signatures,proof=hashes,seed=SEED,origins=n,header=HEADER,
                      source=NAME,offsets=OFFSETS,times=TIMES,shape=[69,75]))
    print(n,"time offset range",min(clock),max(clock),sha(ledger.read_bytes()))


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        collect(root,int(sys.argv[2]))
    release(root)
