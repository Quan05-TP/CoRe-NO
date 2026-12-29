"""Audit older public trajectory IDs independently of the recent initial-frame manifest."""
from pathlib import Path
import re,sys
from . import archive as ar

BY_NAME={"Scatter":"inclusions","Jump":"discontinuous","Wave":"discontinuous","Maze":"maze"}
H53="a70a03703fceda91998925f78f1adaa2ec1d57e489a3babf20ffabc52620f1c6"
H54="8a9b2f31b32bfa80c6075281d5686c7300b472fd2c41fcf3eaa2e3e073440dae"


def expand(d):
    found=set()
    for stem,entries in d.items():
        for block in entries.split(","):
            bounds=block.split("-")
            for i in range(int(bounds[0]),int(bounds[-1])+1):
                found.add(stem+f"-{i:03d}")
    return found


def older(public,private=None):
    sources={}
    initial={}
    histories={}
    def read(root,key):
        p=root/key
        sources[key]=ar.stamp(p)
        return ar.get(p)
    d=read(public,"h11/inventory.json")
    histories["earlier_ids"]=set.union(*(expand(d[k]["used"])for k in ("Maze","Acoustic")))
    for i in (11,12):
        d=read(public,f"h{i}/results/selection.json")
        histories[f"H{i}"]=set.union(*(set(d[k]["group"])for k in ("Maze","Acoustic")))
    # Includes both disjoint stages of H15. Together they cover every row.
    histories["H15"]={f"Acoustic-{s}-acoustic_scattering_{k}_chunk_{t}-{j:03d}"
       for k,s,n in (("inclusions","train",14),("discontinuous","test",18))
       for t in (n,n+1)for j in range(100)}
    if private:
        for k in ("Acoustic","MoreWave","Maze"):
            d=read(private,f"h15/audit/{k}.json")
            assert len(d["group"])==len(d["initial"])
            initial.update(zip(d["group"],d["initial"]))
        assert histories["H15"]<=initial.keys()
    return histories,sources,initial


def identity(d):
    url=d["url"]
    m=re.search(r"/data/(train|valid|test)/acoustic_scattering_(maze|inclusions|discontinuous)_chunk_([0-9]+)\.hdf5$",url)
    if not m:raise ValueError(url)
    s,k,t=m.groups()
    key=f"Maze-{s}-"if k=="maze"else f"Acoustic-{s}-acoustic_scattering_{k}_"
    return key+f"chunk_{t}-{int(d['row']):03d}"


def audit(home,old,public,private=None,front=True):
    groups,src,initial=older(public,private)
    path=old/"manifest.json"
    sig=ar.stamp(path)
    assert sig==(H54 if front else H53)
    coverage={}
    for name,m in ar.get(path)["panels"].items():
        if name not in BY_NAME:continue
        f=old/(name+"Sources.json")
        assert ar.stamp(f)==m["provenance"]
        ids={identity(r["info"]):r["info"]["initial"]for r in ar.get(f)}
        assert len(ids)==m["records"]
        previous=set()
        t={}
        for k,a in groups.items():
            t[k]=len((ids.keys()&a)-previous)
            previous|=a
        n=len(ids.keys()&previous)
        match=sum(initial.get(i)==h for i,h in ids.items())
        if private and front and name=="Jump":assert match==n==100
        coverage[name]=dict(records=len(ids),known=n,first_match=t,identical_start=match)
    result=dict(split=sig,evidence=src,panels=coverage,scope="public acoustic identity check")
    ar.put(home,result)
    print(home.name,ar.stamp(home),coverage,flush=True)


if __name__=="__main__":
    dest,d,pub,prv=sys.argv[1:]
    for name in ("split53a","split54a"):
        audit(Path(dest)/(name+".json"),Path(d)/name,Path(pub),Path(prv)if prv!="-"else None,name=="split54a")
