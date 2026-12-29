"""Three follow-up panels. A public training split used only as held data."""
from pathlib import Path
import sys,itertools
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
import h5py
from .archive import get,put,sha
from .cut_data import (assemble,thermal,metadata,fetch,previous,inventory,A)
from .span_data import S,Header
from .center_plan import PANELS,UNITS

COUNTS=(100,48,160)
WINDOWS=(900,3456,800)
CASES=tuple(itertools.product((31000,57000,79000,129000,171000,203000),(.9,1.45,2.65,3.55),range(2)))
SMOKE=tuple("""144307_0.23271 198010_0.20486 238834_0.20075 296423_0.22659
337393_0.23537 391455_0.29051 392020_0.21590 415374_0.21106 431752_0.37519
452245_0.21521 471651_0.27874 496019_0.36588 540888_0.28102 600790_0.26581
61749_0.20788 646044_0.28534 795128_0.24188 806439_0.22219 891593_0.25952
950647_0.24417""".split())


def sources():
    items={f.panel:f for f,_ in inventory()}
    yield "Scatter",replace(items["Jump"],index=33,url=A.url("inclusions",33,"valid")),range(100)
    for i,k in enumerate(SMOKE):
        p=S.BASE+"NavierStokes2D_train_"+k+"_32.h5"
        yield "Plume",replace(items["Smoke"],index=i,url=p,key="train/u"),range(8)


def header(root,name,f,ids):
    if name=="Scatter":return metadata(root,name,f,ids)
    path=f.proof(root)
    if path.exists():
        assert get(path)["file"]==vars(f)
        return
    reader=Header(f)
    with h5py.File(reader,"r")as data:
        v=data[f.key]
        assert v.shape==(32,56,128,128) and v.dtype.str==f.dtype and not v.chunks
        assert v.id.get_offset()==f.offset
        t=data["train/t"][:]
        assert t.shape==(32,56)and np.all(t==t[:1])and np.all(np.diff(t[0])>0)
        b=data["train/buo_y"][:]
        assert (b==b.flat[0]).all()and round(float(b.flat[0]),5)==float(SMOKE[f.index].split("_")[-1])
    put(path,dict(file=vars(f),clock=t[0].tolist(),head=sha(reader.head),
            ranges=[[s,n,sha(a)]for (s,n),a in sorted(reader.blobs.items())]))


def collect(root,mode,workers=6):
    failed=[]
    with ThreadPoolExecutor(max_workers=workers)as pool:
        if mode=="header":
            jobs={pool.submit(header,root,n,f,ids):(n,f.index)for n,f,ids in sources()}
        else:
            assert mode=="public"
            jobs={pool.submit(fetch,root,n,f,j,first_plume=0):(n,f.index,j)
                  for n,f,ids in sources()for j in ids}
        for i,t in enumerate(as_completed(jobs)):
            try:t.result()
            except Exception as e:
                failed.append(jobs[t])
                print("failed",jobs[t],type(e).__name__,str(e)[:120],flush=True)
            if (i+1)%25==0:print("complete",i+1,len(jobs),flush=True)
    print(mode,"finished",len(jobs)-len(failed),len(failed),flush=True)
    if failed:raise RuntimeError(failed[:5])


def join(root):
    prior=previous(root.parent.parent)
    for study,n in (("cut","Wave"),("witness","Wave"),("fork","Wave"),("fork","Scatter"),
                    ("cut","Plume"),("witness","Plume")):
        saved=get(root.parent/study/"panels"/(n+"Sources.json"))
        prior["Wave" if n=="Scatter" else n].update(q["proof"]["initial"]for q in saved)
    prior["Scatter"]=prior["Wave"]
    assemble(root,PANELS,COUNTS,UNITS,WINDOWS,prior)


if __name__=="__main__":
    root=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="thermal":thermal(root,table=CASES,start_seed=10611139,stride=1931)
    elif mode=="assemble":join(root)
    else:collect(root,mode)
