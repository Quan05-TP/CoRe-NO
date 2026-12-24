"""Legacy H24 forecasts on the public supplement, for the broad envelope.

Reuse the exact H25 competing inverse and thermal readers with no adaptation.
This process never reads the reference directory or the sibling responses.
"""
from pathlib import Path
import sys,json
import numpy as np
from continuum25 import historical as L, acoustic as A
from . import material as Q, exterior as X
I, H = Q.I, Q.H


def source(root,which,mode,pin):
    assert which == "public26" and mode in H.MODES
    return Q.masked(root/"external26",mode,pin,Q.PUBLIC)


def collect(artifacts,root,mode,pin,left=0,stride=1):
    assert stride>0 and 0<=left<stride
    current=L.source
    try:
        L.source = source
        L.invert(artifacts,root,"public26",mode,left,stride,pin)
    finally:
        L.source=current


def finalize(artifacts,root,mode,pin):
    current=L.source
    try:
        L.source=source
        for i in range(8):
            L.finish(artifacts,root,mode,i,("public26",),pin)
    finally:
        L.source=current


def reference(root,exterior,paired):
    for mode in H.MODES:
        x=Q.joint(root,mode,exterior,paired)
        A.run(x,mode,root/"trace26")


def verify(root,exterior,paired):
    files,observed = {},{}
    for m in H.MODES:
        t = source(root,"public26",m,exterior)
        x = Q.joint(root,m,exterior,paired)
        observed[m]=I.tag(x)
        for i in range(8):
            f=L.base(root,"public26",m)/f"round{i}.npz"
            L.verify(f,t,m,i)
            files[f.relative_to(root).as_posix()] = H.checksum(f)
        for arm in ("Trace","TraceJ0"):
            f=root/"trace26"/f"{m}_{arm}.npz"
            with np.load(f,allow_pickle=False)as z:
                assert str(z["input"])==observed[m] and str(z["mode"])==m
                assert str(z["arm"])==arm and float(z["seconds"])>0
                assert z["output"].shape==(Q.TOTAL,16) and np.isfinite(z["output"]).all()
            files[f.relative_to(root).as_posix()]=H.checksum(f)
    return dict(files=files, prior=L.D.REGISTRY, controls=list(L.NAMES),
                inputs=observed, exterior=exterior, paired=paired)


if __name__=="__main__":
    cmd=sys.argv[1]
    storage,root=map(Path,sys.argv[2:4])
    pub=sys.argv[4]
    if cmd=="inverse":
        collect(storage,root,sys.argv[5],pub,int(sys.argv[6]),int(sys.argv[7]))
    elif cmd=="finish":
        finalize(storage,root,sys.argv[5],pub)
    elif cmd=="trace":
        reference(root,pub,sys.argv[5])
    elif cmd=="commit":
        p=Path(sys.argv[6])
        print(H.receipt(p,verify(root,pub,sys.argv[5])))
    else:
        raise ValueError(cmd)
