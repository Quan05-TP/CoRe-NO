"""Factorial screen for augmentation and the time policy."""
from pathlib import Path
import time,sys
import numpy as np
from . import age_transfer as M
R,A,F,Q,B=M.R,M.A,M.F,M.R.Q,M.B
U=M.Z.U
FIXED=("Exact","Jitter","Translate","Broad")


def export(root,n):
    U.seal(root,n)
    f=root/U.LABEL/f"base{n}.npy"
    if not f.exists():
        tmp=f.with_suffix(".part.npy")
        a=np.lib.format.open_memmap(tmp,mode="w+",dtype="f4",shape=(n,4,23,20,20))
        for i in range(n):
            a[i]=U.item(root,i)[0]
        a.flush()
        del a
        tmp.replace(f)
    print(n,R.digest(f),flush=True)


def draw(v,b,rng,arm,mode):
    g=M.T.generate(rng,b,len(v))
    if arm in ("Exact","Translate"):
        h=rng.integers(0,2,b//4)
        g[:,2]=U.D.INJECT+3+h.repeat(2)*4
    if arm in ("Exact","Jitter"):
        g[:,3]=0
    x,y=Q.read(v,mode,g)
    return x,y


def fit(v,dev,mode,arm,seed,steps,width=160):
    old=M.draw
    def adapt(d,b,r):
        return draw(d,b,r,arm,mode)
    M.draw=adapt
    try:
        return M.fit(v,dev,mode,"Balanced",steps,seed,width=width)
    finally:
        M.draw=old


def screen(root,n,mode,steps,arms):
    v=np.load(root/U.LABEL/f"base{n}.npy",allow_pickle=False,mmap_mode="r")
    obs,y=A.data(root,"screen",mode,True)
    val=A.data(root,"learn",mode,True)
    for kind in arms:
        model,logs,states=fit(v,val,mode,kind,691005,steps)
        i,model[0].params=states[0]
        p=M.orbit(model,obs)
        print(mode,n,steps,kind,i,round(logs[-1][-1],2),*np.round(F.scores(y,p),4),flush=True)


if __name__=="__main__":
    root,n=Path(sys.argv[1]),int(sys.argv[2])
    if sys.argv[3]=="export":
        export(root,n)
    else:
        screen(root,n,sys.argv[3],int(sys.argv[4]),sys.argv[5:]or FIXED)
