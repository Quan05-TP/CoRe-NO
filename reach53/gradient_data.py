"""Second archive rows, plus wave, smoke and matched controlled convection."""
from pathlib import Path
from dataclasses import replace
import itertools
import sys
import numpy as np
from . import archive as ar, transfer_data as gym, horizon_data as hd
from . import horizon_split as hs, horizon_thermal as ht
from . import origin_data as origin
from .aperture import PRICE,N,COMMON

PUBLIC = "dfadabbbef0b164bd100aa8372d7c5ae7d537feaf40cedfdfb1aaf72547800b8"
PANELS = ("Maze","Plume","Rolls")+gym.PANELS
COUNTS = (100,160,48)+gym.COUNTS
UNITS = (100,20,24)+gym.UNITS
WINDOWS = (2700,2400,3456)+gym.WINDOWS
SAMPLES = tuple(itertools.product((41000,67000,102000,141000,189000,209000),
                                  (.92,1.51,2.39,3.63),range(2)))
START = (39150671,1811)


def inventory():
    for f in origin.inventory():
        if f.panel=="Plume":
            yield f
        elif f.panel=="Maze":
            yield replace(f,pos=4,url=f.url.replace("_chunk_5.","_chunk_4."))


def work(f):
    if f.panel=="Plume":
        for j in range(8):yield 8*f.pos+j,j+16,f.pos
    else:
        yield from hd.work(f)


def clock(root):
    # The public rows have a different, explicit field domain and were
    # acquired through the ordinary split validator.
    prev=root/"split58a"
    assert ar.stamp(prev/"manifest.json")==PUBLIC
    return prev


def public_records(root):
    prev=clock(root)
    old=ar.get(prev/"manifest.json")
    for d in gym.TASKS:
        src=prev/(d.panel+"Sources.json")
        assert ar.stamp(src)==old["panels"][d.panel]["provenance"]
        for r in ar.get(src):
            x=r["info"]
            assert x["url"]==d.url
            yield x["initial"],gym.identity(d,x["row"]),x["block"]


def merge(root):
    from collections import Counter
    dst=root/"split59a"
    field=root/"field59a"
    past=clock(root)
    previous=ar.get(past/"manifest.json")
    g=ar.get(root/"snapshot59a"/"manifest.json")
    a=ar.get(root/"trio59a"/"manifest.json")
    assert set(g["panels"])==set(gym.PANELS) and set(a["panels"])==set(PANELS[:3])
    records={**g["panels"],**a["panels"]}
    pilots={}
    catalog=[]
    keys=("initial","id","block")
    prior=[set(s) for s in zip(*public_records(root))]
    for k,p in enumerate(PANELS):
        f=records[p]
        assert (f["records"],f["units"],f["windows"])==(COUNTS[k],UNITS[k],WINDOWS[k])
        q=(root/("trio59a" if k<3 else "snapshot59a"))/(p+"Sources.json")
        assert ar.stamp(q)==f["provenance"]
        src=ar.get(q)
        assert len(src)==COUNTS[k]
        for r in src:
            data=r["info"]
            id_=hs.identity(data,True) if k<3 else gym.identity(gym.TASKS[k-3],data["row"])
            assert id_ is not None
            catalog.append((data["initial"],id_,data["block"]))
        ar.write(dst/q.name,q.read_bytes())
        for role in ("pilot","extra","answer"):
            # Pilot, acquisitions and answers are only hash checked at merge.
            z=root/(role+("59t" if k<3 else "59g"))/(p+".npz")
            assert ar.stamp(z)==f[role]
            ar.write(root/(role+"59a")/z.name,z.read_bytes())
        pilots[p]=f["pilot"]
    h=ar.get(root/"trio59a"/"mesh.json")
    ar.put(dst/"mesh.json",h)
    ar.put(root/"pilot59a"/"pilot.json",pilots)
    collisions={}
    overlap={}
    for key,items,old in zip(keys,zip(*catalog),prior):
        collisions[key]=len(items)-len(set(items))
        overlap[key]=sum(x in old for x in items)
    clean=g["eligible"] and a["eligible"] and not any(collisions.values()) and not any(overlap.values())
    info=dict(panels=records,eligible=clean,collisions=collisions,prior_transfer=overlap,history=g["prior"],
              sources=g["sources"],extra_history=PUBLIC,mesh=a["mesh"],mesh_hash=ar.stamp(dst/"mesh.json"),
              pilot=ar.stamp(root/"pilot59a"/"pilot.json"))
    ar.put(dst/"manifest.json",info)
    print("split",ar.stamp(dst/"manifest.json"),clean,collisions,overlap,a["mesh"],flush=True)


def partition(root,previous,public,private):
    # Add the full historical keys through Origin to the common validator.
    def history(seen,items,blocks,sources):
        data=gym.prior(root,previous,public,private)
        for left,right in zip((seen,items,blocks,sources),data):
            left.update(right)
    hs.split(root/"field59a",previous,root/"pilot59t",root/"extra59t",root/"answer59t",root/"trio59a",
             survey=(PANELS[:3],COUNTS[:3],UNITS[:3],WINDOWS[:3],SAMPLES,inventory,work),
             past=root/"split53a",start=START,audit_extension=history)
    gym.partition(root,previous,public,private,tag="59g",audit_dir="snapshot59a",offset=96)
    merge(root)


if __name__=="__main__":
    mode,home,*rest=sys.argv[1:]
    base=Path(home)
    if mode=="simulate":
        ht.run(base/"field59a",int(rest[0]),base/"medium55a",SAMPLES,START)
    elif mode=="classic":
        hd.download(base/"field59a",int(rest[0]),inventory,work)
    elif mode=="retrieve":
        gym.retrieve(base/"field59g",int(rest[0]),offset=96)
    elif mode=="split":
        partition(base,*map(Path,rest))
    else:
        raise ValueError(mode)
