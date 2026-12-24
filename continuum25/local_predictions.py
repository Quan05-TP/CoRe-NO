"""Hash every historical and analytical forecast made outside the cluster."""
from pathlib import Path
import json,sys
import numpy as np
from . import material as E, historical as B
H,I=E.H,E.I
CLOSED="fe2031da27dc6b2497fb2766158280694af266c81801ae8f38eab970f5c406ae"
TOTAL=E.SIZE+H.FULL


def census(root):
    ledger={}
    for mode in H.MODES:
        x=E.inputs(root,root/"deployment25",mode,CLOSED)
        for arm in ("Trace","TraceJ0"):
            f=root/("analytic"+str(TOTAL))/(mode+"_"+arm+".npz")
            with np.load(f,allow_pickle=False)as z:
                assert str(z["input"])==I.tag(x)and str(z["arm"])==arm and str(z["mode"])==mode
                assert z["output"].shape==(TOTAL,16)and np.isfinite(z["output"]).all()
                assert float(z["seconds"])>0
                ledger[f.relative_to(root).as_posix()]=H.checksum(f)
        for d,sl in (("main",slice(0,H.MAIN)),("scatter",slice(H.MAIN,H.FULL))):
            for i in range(8):
                f=B.base(root,d,mode)/f"round{i}.npz"
                B.verify(f,x[sl],mode,i)
                ledger[f.relative_to(root).as_posix()]=H.checksum(f)
    assert len(ledger)==36 and len(B.NAMES)==43
    return dict(files=ledger,controls=B.NAMES,prior=B.D.REGISTRY,closed=CLOSED,
                public=H.PIN,second=E.EXTRA)


if __name__=="__main__":
    root=Path(sys.argv[1])
    print(H.receipt(Path(sys.argv[2]),census(root)))
