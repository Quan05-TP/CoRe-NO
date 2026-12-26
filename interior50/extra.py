"""Curate the six large C runs. No training, no model outputs."""
import io,sys,hashlib,zipfile
from pathlib import Path
import requests
import numpy as np
from interval46 import acquire as A,cases as C,geometry as G
from design43 import records as R

URL=A.BASE+"17529345/files/SIMULATIONS_C.zip/content"
MD5="6e9f6c6564135ddc1ac05cd3972792d7"
SIZE=10253848073
LARGE=(12,13,15,16,17,18)
SITES=np.array(C.sites()+G.CORE)
WIDTHS=(1,2,3,4)


def crops(t):
    n,m=t.shape
    assert n==m and n>=384 and t.dtype==np.float64 and np.isfinite(t).all()
    x,y=SITES.T
    for stride in WIDTHS:
        step=10*stride
        for a in (1,3,5,7):
            for b in (1,3,5,7):
                i,j=a*n//8,b*n//8
                z=t[i-step:i+step,j-step:j+step]+.5
                u=z.reshape(20,stride,20,stride).mean((1,3))
                yield u[x,y].astype(np.float32)


def separate(home,name,samples,meta,source):
    a=np.concatenate(samples)
    m=np.asarray(meta,dtype=np.int32)
    x,y,m=C.subset(a[:,:,:-16],a[:,-1,-16:]-a[:,-2,-16:],m)
    info=dict(inputs=C.pack(home/(name+"Inputs.zip"),dict(x=x)),rows=len(x),
              labels=C.pack(home/(name+"Labels.zip"),dict(y=y,meta=m)),archive=name,index=source)
    R.put(home/(name+"Fields.json"),R.encode(info))
    print("prepared",name,len(x),R.pin(info),flush=True)


def prepare(home):
    from scipy.io import loadmat
    root=home/"fields50"
    root.mkdir(exist_ok=True,parents=True)
    path=root/"SIMULATIONS_C.zip"
    with requests.Session()as sess:A.get(sess,URL,0,SIZE,path,SIZE)
    h=hashlib.md5()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    assert h.hexdigest()==MD5
    src=dict(url=URL,md5=MD5,sha=R.checksum(path),shapes={})
    blocks=[]
    rows=[]
    with zipfile.ZipFile(path)as z:
        for plane,label in enumerate(("center","boundary")):
            for i in LARGE:
                parts=[]
                for j in range(1,11):
                    k=f"SIMULATIONS_C/C{i}/T_{label}_{j}.mat"
                    with z.open(k)as stream:
                        t=loadmat(io.BytesIO(stream.read()),variable_names=["Tred"])["Tred"]
                    if j==1:src["shapes"][k]=list(t.shape)
                    else:assert src["shapes"][k.replace("_"+str(j)+".mat","_1.mat")]==list(t.shape)
                    parts.append(np.stack(list(crops(t))))
                    del t
                a=np.stack(parts,1)
                assert a.shape==(64,10,len(SITES))
                for t in range(6):
                    blocks.append(a[:,t:t+5])
                    rows.extend([plane,i,s,t] for s in WIDTHS for _ in range(16))
                print("plane",label,i,len(rows),flush=True)
    assert len(rows)==4608
    separate(home,"Porous",blocks,rows,src)


if __name__=="__main__":prepare(Path(sys.argv[1]).resolve())
