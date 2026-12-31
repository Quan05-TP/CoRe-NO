"""Inspect public release metadata only, for a genuinely different generator."""
from pathlib import Path
import json,sys,time,re,requests
from .registry import ar
REPO="ru1ch3n/PDE-OBS"
ROOT="sources170"
HOSTS=["https://hf-mirror.com","https://huggingface.co"]


def public(home,path,name):
    f=home/ROOT/name
    if not f.exists():
        for host in HOSTS:
            try:
                r=requests.get(host+path,timeout=28)
                r.raise_for_status()
                d=r.json()
                assert isinstance(d,dict)
                ar.put(f,d)
                break
            except Exception as e:print(host,type(e).__name__,flush=True)
    return ar.get(f)


def manifest(home):
    d=public(home,"/api/datasets/"+REPO,"source.json")
    rev=d["sha"]
    assert d["id"]==REPO and re.fullmatch("[0-9a-f]{40}",rev)
    m=public(home,"/datasets/"+REPO+"/resolve/"+rev+"/release_manifest.json","manifest.json")
    return rev,m


if __name__=="__main__":
    home=Path(".")
    (home/ROOT).mkdir(exist_ok=True)
    rev,m=manifest(home)
    print("source",rev,ar.stamp(home/ROOT/"manifest.json"),list(m)[:10])
    for k,v in m.items():
        if isinstance(v,list):
            print(k,len(v),json.dumps(v[0])[:470])
            for r in v:
                if "heat" in str(r)and ".h5" in str(r) and ".h5."not in str(r):
                    print(json.dumps(r)[:330])
                    break
        else: print(k,str(v)[:100])
