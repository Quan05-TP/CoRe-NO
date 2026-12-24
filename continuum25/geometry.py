"""Immutable panel order and common, double-precision loss functions for H25."""
from pathlib import Path
import csv,hashlib,io,json,os,zipfile
import numpy as np
from . import roster as R
H,I,E=R.H,R.I,R.E
NS=len(R.SEEDS)
A=len(R.NAMES)
LOOK=H.FULL
POLICY=R.POLICIES
PANEL=R.PANELS
FAMILY=R.FAMILIES
G=E.NFILE
M=R.QUADS
J=R.SIZE
SIM=E.SIZE
TOTAL=R.COUNT
EXTERNAL=R.permutation()
CONTROL=np.argsort(E.shuffled())
ORDER=np.r_[EXTERNAL,LOOK+CONTROL]
LEVEL=np.array([E.level(i,d) for i,d in E.blocks()])
RESOLUTION=((100,120,140,160),)*2+(("80x48","96x64","120x80","128x96"),)
AGES=(3,7)
QSL={k:slice(i*M,(i+1)*M)for i,k in enumerate(FAMILY)}
SIMSL={k:slice(i*M*4,(i+1)*M*4)for i,k in enumerate(FAMILY)}
ALLSL={**R.CUT,**{k:slice(s.start+LOOK,s.stop+LOOK)for k,s in SIMSL.items()}}
PROFILES=tuple(k for k in R.NAMES if k.startswith("Response."))
MECHANISMS=tuple(k for k in PROFILES if k!=H.BUS)
# Simulations in the bank have no stored gain. Network outputs have
# already been returned from 0.025 units by the deployment driver.
assert A==44 and NS==8 and J==3*M and TOTAL==LOOK+4*J
assert np.equal(np.sort(ORDER),np.arange(TOTAL)).all()
assert (np.bincount(LEVEL)==144).all()


def table(path,rows):
    path=Path(path)
    if not rows:
        raise ValueError("empty table")
    path.parent.mkdir(exist_ok=True,parents=True)
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b=s.getvalue().encode("utf8")
    if not path.exists():
        with path.open("xb")as f:
            f.write(b)
    if path.read_bytes()!=b:
        raise ValueError("refusing to replace "+path.name)


def array(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    assert data.dtype.kind in "biuf"and np.isfinite(data).all()
    if not path.exists():
        tmp=path.with_suffix(".part")
        with tmp.open("wb")as h:
            np.save(h,data,allow_pickle=False)
        tmp.replace(path)
    a=np.load(path,allow_pickle=False,mmap_mode="r")
    assert a.dtype==data.dtype and np.array_equal(a,data)


def by_policy(mask,k,a,b):
    # Both alternatives are immutable potential outcomes. k=0 deploys
    # the pilot decision row by row, including for siblings.
    if k==1:
        return a
    if k==2:
        return b
    assert k==0 and a.shape==b.shape and mask.shape==(len(a),) and mask.dtype==bool
    return np.where(mask.reshape((-1,)+(1,)*(a.ndim-1)),b,a)


def contrast(x):
    # Row order after inverse shuffle. Last axis is space or sensor.
    q=np.asarray(x,dtype=np.float64).reshape(-1,4,x.shape[-1])
    a,b,c,d=np.moveaxis(q,1,0)
    return .25*np.stack((b+d-a-c,a+b-c-d,b+c-a-d),1)


def rms(x):
    a=np.asarray(x,dtype=np.float64)
    return np.sqrt(np.square(a).mean(-1))


def norm2(x):
    return np.square(np.asarray(x,dtype=np.float64)).sum(-1)


def ratio(a,b):
    if np.ndim(a)==np.ndim(b)==0:
        return float(a/b)if b>0 else np.nan
    v=np.full(np.broadcast(a,b).shape,np.nan)
    return np.divide(a,b,out=v,where=np.asarray(b)>0)


def points(a,b):
    return 100.*(1.-ratio(a,b))


def region_power(z):
    a=np.asarray(z,dtype=np.float64)
    assert a.ndim==2 and a.shape[1]==16
    q=np.square(a).reshape(-1,2,2,2,2).mean((2,4)).reshape(-1,4)
    return np.column_stack((np.square(a).mean(1),q))


def invert_policy(x):
    assert x.shape==(2,TOTAL,75)and np.array_equal(x[0,:,:16],x[1,:,:16])
    return H.choice(x[0,:,:16])


def signed_bins():
    # Keys are family index, source resolution, age and [file,quartet].
    sel=np.ones((G,4),bool)
    for f,k in enumerate(FAMILY):
        for j in (-1,0,1,2,3):
            level=sel if j<0 else sel&(LEVEL[:,None]==j)
            name="all" if j<0 else str(RESOLUTION[f][j])
            yield f,name,"all",level
            if f==2:
                for a in range(2):
                    yield f,name,str(AGES[a]),level&((np.arange(4)%2)==a)


def score_fields(p,y):
    # Forecast [rows,16], chronological for the external applications
    # and source file order for the paired bank.
    assert p.shape==y.shape==(TOTAL,16)and y.dtype==np.float64
    return rms(p[:LOOK]-y[:LOOK]),norm2(contrast(p[LOOK:])-contrast(y[LOOK:])).reshape(3,G,4,3)


def summary(x,b):
    # x[replicate,case], b[case]. Hold appears once even if repeated
    # on every replicate for the paired draw.
    assert x.ndim==2 and b.shape==(x.shape[1],)
    return dict(rmse=x.mean(),hold=b.mean(),skill=points(x.mean(),b.mean()),
        pooled=points(np.square(x).mean(),np.square(b).mean()),
        hit=np.mean(x<b),ties=np.mean(x==b))


def archive(folder,names,to,compression=4):
    # Never pick up unrelated files. Only simple artifact names here.
    names=sorted(names)
    assert len(set(names))==len(names)and all(Path(p).name==p for p in names)
    if not to.exists():
        tmp=to.with_suffix(".part")
        with zipfile.ZipFile(tmp,"w",compression=8,compresslevel=compression)as z:
            for p in names:
                z.write(folder/p,p)
        tmp.replace(to)
    with zipfile.ZipFile(to)as z:
        assert z.namelist()==names
        for p in names:
            assert hashlib.sha256(z.read(p)).hexdigest()==H.checksum(folder/p)
    print("archive",to.name,to.stat().st_size,H.checksum(to),flush=True)
