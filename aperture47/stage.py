"""Invoke the sealed H47 models without refitting, on the two additional movies."""
import sys,io,zipfile
from pathlib import Path
import numpy as np
from interval46 import cases as C, geometry as G
from design43 import records as R
from . import obtain as O,forward as F,statistics as Z,audit as A,release
KEY="Stages"
PANELS=("Movie1","Movie2")
SITES=C.sites()+G.CORE
AXES=np.arange(-10,10)
N=960


def crops(plane):
    assert plane.ndim==2 and min(plane.shape)>=40 and np.isfinite(plane).all()
    x,y=np.asarray(SITES).T
    n,m=plane.shape
    for step in (1,2):
        for i in (1,3,5,7):
            for j in (1,3,5,7):
                a=(i*n//8+np.arange(-10*step,10*step))%n
                b=(j*m//8+np.arange(-10*step,10*step))%m
                assert len(set(a))==len(set(b))==step*20
                square=plane[np.ix_(a,b)].reshape(20,step,20,step).mean((1,3),dtype=np.float64)
                yield square[x,y].astype(np.float32)


def movie(data):
    import h5py
    with h5py.File(data)as h:
        temp=h["temp"]
        keys=sorted(temp,key=int)
        assert len(keys)>=7 and all(int(b)-int(a)==1 for a,b in zip(keys,keys[1:]))
        chosen=keys[-7:]
        parts=[]
        for k in chosen:
            u=np.squeeze(temp[k][...])
            assert u.dtype.kind=="f"
            parts.append(list(crops(u)))
        a=np.stack(parts,1)
        assert a.shape==(32,7,len(SITES))
        return a,dict(shape=list(u.shape),frames=chosen,count=len(keys))


def prepare(home):
    import tempfile,shutil
    path,src=O.download(home)
    root=path.parent
    blocks=[]
    rows=[]
    src["movies"]={}
    with zipfile.ZipFile(path)as z:
        for i in range(1,11):
            for j in (1,2):
                k=f"SIMULATIONS_A/A{i}/Results/movie_xcut_t_{j}.h5"
                with z.open(k)as f,tempfile.TemporaryFile(dir=root)as tmp:
                    shutil.copyfileobj(f,tmp,length=1048576)
                    assert tmp.tell()==z.getinfo(k).file_size
                    tmp.seek(0)
                    a,d=movie(tmp)
                src["movies"][k]=d
                for t in range(3):
                    blocks.append(a[:,t:t+5])
                    rows.extend([j-1,i,s,t]for s in (1,2)for _ in range(16))
                print("movie",i,j,d,flush=True)
    a=np.concatenate(blocks)
    assert len(a)==N*2
    x=a[:,:,:-16]
    y=a[:,-1,-16:]-a[:,-2,-16:]
    m=np.asarray(rows,dtype=np.int32)
    C.subset(x,y,m)
    group(KEY,m)
    info=dict(inputs=C.pack(home/(KEY+"Inputs.zip"),dict(x=x)),rows=len(x),
        labels=C.pack(home/(KEY+"Labels.zip"),dict(y=y,meta=m)),archive=KEY,index=src)
    R.put(home/(KEY+"Fields.json"),R.encode(info))
    print("prepared",KEY,R.pin(info),flush=True)


def group(key,m):
    assert key==KEY and m.shape==(2*N,4)and m.dtype==np.int32
    masks=[m[:,0]==j for j in range(2)]
    units=[]
    pieces=[]
    labels=[]
    strata=[]
    for name,q in zip(PANELS,masks):
        assert q.sum()==N
        for i in range(1,11):
            w=q&(m[:,1]==i)
            assert w.sum()==96
            units.append(w)
            labels.append([name,i,96])
        for j in (2,3):
            for i in ((1,2)if j==2 else (0,1,2)):
                w=q&(m[:,j]==i)
                assert w.sum()==(480 if j==2 else 320)
                pieces.append(w)
                strata.append([name,j,i,int(w.sum())])
    assert np.all(np.stack(units).sum(0)==1)
    return masks,np.stack(units+pieces),dict(groups=labels,strata=strata)


def register(code):
    # Only on this separate scoring process. Preserve the exact H47 source
    # and inference files. The input count, grouping and receipt pin change.
    A.CODE=R.digest(code)
    F.COUNTS[KEY]=2*N
    Z.PANELS[KEY]=PANELS
    Z.MULT[KEY]=(10,10)
    for k in PANELS:Z.RATES[k]=N
    Z.force=group


if __name__=="__main__":
    home=Path(sys.argv[1]).resolve()
    code,mode=sys.argv[2:4]
    F.U.pinned(home,code)
    register(code)
    if mode=="prepare":prepare(home)
    elif mode=="release":release.release(home,[KEY],release.time.monotonic()+6000)
    elif mode=="-1":F.cpu(home,code,[KEY])
    else:F.gpu(home,code,int(mode),[KEY])
