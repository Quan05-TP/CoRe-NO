"""Export every local exploratory row without storing a prediction or target."""
from pathlib import Path
import statistics
import sys
from .archive import get,stamp,put
from .compass import ARMS,CONTROLS
from .wavelength import ARMS as SECOND
from .compass_dev import PANELS,REF
from .span_score import rows

SEED=545171


def summarize(root,dest):
    a=get(root/f"score{SEED}.json")
    b=get(root/f"waves{SEED}.json")
    assert a["design"]==b["design"] and a["inputs"]==b["inputs"]==REF
    assert a["seed"]==b["seed"]==SEED
    for c in CONTROLS:
        assert a["rows"][c]==b["rows"][c] and a["training"][c]==b["training"][c]
    allrows={**a["rows"],**b["rows"]}
    assert set(allrows)==set(CONTROLS+ARMS+SECOND)
    record=[]
    files={}
    for name,entry in allrows.items():
        f=root/(name+str(SEED)+".json")
        m=get(f)
        assert m["file"]==stamp(f.with_suffix(".pt"))
        stats=m["stats"]
        assert (stats["model"],stats["seed"])==(name,SEED)
        assert a["design"]==[m["training"],stats["limit"],stats["steps"],stats["draw"],stats["lr"],stats["batch"]]
        files[name]=m["file"]
        for tick,v in entry.items():
            assert set(v)==set(PANELS)
            for gap in ("0","4","8","14"):
                tab={p:v[p][gap]for p in PANELS}
                tab["Macro"]={k:statistics.mean(q[k] for q in tab.values())for k in tab[PANELS[0]]}
                for p,q in tab.items():
                    used,seconds=stats["used"][tick]
                    record.append(dict(reader=name,clock=tick,updates=used,seconds=seconds,
                          params=stats["parameters"],panel=p,gap=gap,**q))
    assert len(record)==800
    rows(dest/"results.csv",record)
    put(dest/"evidence.json",dict(exploratory=True,seed=SEED,design=a["design"],checkpoints=files,
             archive=REF,results=stamp(dest/"results.csv")))


if __name__=="__main__":summarize(*map(Path,sys.argv[1:]))
