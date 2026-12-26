"""Common development set, assembled only from five already released comparisons."""
from pathlib import Path
import json,hashlib
import numpy as np


def read(bases):
    from horizon27 import custody as S
    from transport28 import custody as T
    from inverse29 import custody as U
    from escape30 import custody as V
    from resolve31 import custody as W
    assert len(bases)==5
    xs,ys,labels=[],[],[]
    for number,(path,module)in enumerate(zip(bases,[S,T,U,V,W]),27):
        folder=Path(module.__file__).parent
        assert (folder/"return.json").is_file()
        assert (folder/"report/manifest.json").is_file()
        assert module.A.MODE=="Thermal1Now"
        x,a=module.blocks(path/"records","observed")
        y,b=module.blocks(path/"records","sealed")
        assert a==b and x.shape==(len(y),75) and y.shape==(len(x),160)
        for label,col in module.A.CUT.items():
            k=f"H{number}"+label
            xs.append(x[col])
            ys.append(y[col])
            labels.extend([k]*len(x[col]))
        assert np.array_equal(np.concatenate(xs)[-len(x):],x)
        print(number,len(x),flush=True)
    return np.concatenate(xs),np.concatenate(ys),np.array(labels)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()


def assemble(bases,dest):
    x,y,k=read(bases)
    assert x.dtype==y.dtype==np.float32 and np.isfinite(x).all() and np.isfinite(y).all()
    report=[]
    for label in dict.fromkeys(k):
        mask=(k==label)
        report.append(dict(panel=label,n=int(mask.sum()),x=digest(x[mask]),y=digest(y[mask])))
    with dest.open("xb")as f:np.savez(f,x=x,y=y,k=k)
    return report


def load(path):
    with np.load(path,allow_pickle=False)as z:
        return z['x'],z['y'],z['k']
