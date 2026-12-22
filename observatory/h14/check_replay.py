"""Recompute the action rankings and hindsight statistics from public errors."""
from pathlib import Path
import csv,json,math,sys
import numpy as np
from observatory.inputs import sha
from . import menu,prepare,replay

def check(root):
    archive=root/"replay"
    formal=root/"results"
    meta=json.loads((archive/"audit.json").read_bytes())
    if meta["pin"]!=sha(formal/"seal.json") or meta["code"]!=sha(Path(replay.__file__)):
        raise ValueError("different seal or implementation")
    def read(name):
        f=archive/(name+".csv")
        if sha(f)!=meta["files"][f.name]:
            raise ValueError("checksum")
        with f.open(encoding="utf8",newline="") as fp:
            return list(csv.DictReader(fp))
    rows=read("actions")
    summary=read("summary")
    keys={(t,name) for t in prepare.TASKS for name in ("Transfer.Raw","Transfer.Gate")}
    for official in summary:
        t,name=official["task"],official["reader"]
        keys.remove((t,name))
        n,a=prepare.TEST[t],len(menu.PLANS)
        group=[r for r in rows if (r["task"],r["reader"])==(t,name)]
        if [(int(r["index"]),int(r["layout"])) for r in group]!=list(np.ndindex(n,a)):
            raise ValueError("action order")
        def matrix(k):
            return np.array([float(r[k]) for r in group]).reshape(n,a)
        indicator=matrix("active")
        if not np.isin(indicator,[0,1]).all() or not np.all(indicator.sum(1)==1):
            raise ValueError("action")
        chosen=indicator.argmax(1)
        error=matrix("error")
        with np.load(formal/"center.npz",allow_pickle=False) as z:
            actual=z["clock."+t+".Active."+name].mean(0)
        if not np.allclose(error[np.arange(n),chosen],actual,atol=1.e-7,rtol=1.e-7):
            raise ValueError("official error")
        expected=matrix("expected")
        if not np.array_equal(chosen,expected.argmax(1)):
            raise ValueError("policy selection")
        info=replay.summarize(t,name,error,chosen,expected,
                              *[matrix(k)[:,0] for k in ("hold","pilot","norm")])
        for k,v in info.items():
            if isinstance(v,str):
                if official[k]!=v:
                    raise ValueError(k)
            elif not math.isclose(float(official[k]),v,rel_tol=1.e-9,abs_tol=1.e-10):
                raise ValueError(k)
    if keys or len(rows)!=2*sum(prepare.TEST.values())*len(menu.PLANS):
        raise ValueError("incomplete analysis")
    return len(rows)

if __name__=="__main__":
    print(check(Path(__file__).resolve().parent))
