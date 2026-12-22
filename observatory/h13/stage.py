"""Curator. Prepare an input-only package and a private response manifest."""
import sys,json,shutil
from pathlib import Path
import numpy as np
from observatory.inputs import sha
from . import prepare

DIRS=dict(Acoustic="acoustic",RB="convection",Radiative="radiative")
def source(dest,t,part):
    return dest/DIRS[t]/"fast"/(part+".npz")


def check(dest,t,part):
    path=source(dest,t,part)
    meta=json.loads(path.with_suffix(".json").read_bytes())["files"]
    if sha(path)!=meta[path.name]:
        raise ValueError(str(path))
    with np.load(path,allow_pickle=False) as a:
        if ("y" in a.files)==(part=="test"):
            raise ValueError(part)
        if len(a["group"])!=prepare.N[part]:
            raise ValueError("shape")
    return meta


def stage(dest,root):
    if (root/"labels").exists():
        raise ValueError("workspace must not contain labels")
    (root/"data").mkdir(parents=True,exist_ok=True)
    files={}
    labels={}
    for t in prepare.TASKS:
        for k in (("test",) if t=="Radiative" else prepare.N):
            src=source(dest,t,k)
            m=check(dest,t,k)
            name=t+"."+k+".npz"
            target=root/"data"/name
            if not target.exists():
                shutil.copyfile(src,target)
            if sha(target)!=m[src.name]:
                raise ValueError(name)
            files[name]=sha(target)
            if k=="test":
                labels[t+".npz"]=m["labels/test.npz"]
    for name,d in (("inventory",files),("responses",labels)):
        (root/(name+".json")).write_text(json.dumps(d,sort_keys=True))


if __name__=="__main__":
    stage(Path(sys.argv[1]),Path(sys.argv[2]))
