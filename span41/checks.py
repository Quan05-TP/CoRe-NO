"""Development only. Never read H38 or H41 evaluation episodes here."""
from pathlib import Path
import json
import numpy as np
from pulse38 import temperature as T
from inverse29 import sampling as S
from relay35 import guard as G
from anchor40 import headroom
from pulse38 import development as D


def reference(where, dest):
    # Use training start 42 that was unsealed for H38 numerical convergence.
    # Vary the periodic phase of the array. The phases are *dependent*.
    rows=[]
    for ra in T.B.RA:
        file=where/T.B.path(ra,42)
        times={i for _,t,_,_ in T.layout(ra,42) for i in t}
        frames,_=T.B.simulate(file,ra,times,T.DT,T.SIZE)
        seq=[]
        labels=[]
        for width in T.WIDTH:
            for span in T.SPANS:
                for i in T.CUT:
                    for center in range(0,180,9):
                        idx=(center+np.arange(width)-width//2)%180
                        a=30-width//2
                        img=np.stack([frames[j][a:a+width][:,idx] for j in i+np.arange(-4,3)*span])
                        seq.append(T.reduce_cells(img,width))
                        labels.append([ra,width,span,i,center])
        seq=np.asarray(seq,dtype="f4")
        x=S.history(seq)[:,G.D.FIXED]
        y=np.diff(seq[:,-5:,8:12,5:15],axis=1).reshape(len(seq),160)
        rows.append((x,y,np.array(labels)))
        print("suffix42 simulation",ra,len(x),flush=True)
    x,y,l=(np.concatenate(p) for p in zip(*rows))
    assert x.shape==(2700,75) and y.shape==(len(x),160)
    with dest.open('xb') as s:
        np.savez(s,x=x,y=y,l=l)


def data_for_tests(h38,h36,packet,ref):
    # Only H27-31 from the released development file plus disclosed H36.
    x,y,k=D.load(h38/"development.npz")
    assert len(x)==12768
    k=k.astype("U48")
    k[np.flatnonzero(k=="H29Roll").reshape(-1,4)[:,:2].ravel()]="H29RollH"
    k[k=="H29Roll"]="H29RollV"
    rows=[(x,y,k)]
    details={}
    for key,x,y,g,ids in headroom.released(36,h36/"run",packet):
        panel="H36"+key
        rows.append((x,y,np.repeat(panel,len(x))))
        details[panel]=ids
    with np.load(ref,allow_pickle=False) as f:
        x,y,l=f["x"],f["y"],f["l"]
        for ra in T.B.RA:
            i=l[:,0]==ra
            panel="Check"+str(ra)
            rows.append((x[i],y[i],np.repeat(panel,i.sum())))
            details[panel]=l[i]
    x,y,k=(np.concatenate(p) for p in zip(*rows))
    assert x.shape==(26088,75) and y.shape==(len(x),160)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return (x.astype("f4"),y.astype("f4"),k),details
