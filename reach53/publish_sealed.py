"""Verify chain of custody and copy scored artifacts. No model library or data access."""
from pathlib import Path
import json
import hashlib
import sys


def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file,expected):
    assert digest(file)==expected,file
    return json.loads(file.read_bytes())


def release(base,dest,tag,receipt):
    assert tag in ("53a","54a")
    report=base/("brief"+tag)
    committed=base/"audit"
    scores=base/("risk"+tag)
    d=report/"decision.json"
    record=read(d,receipt)
    pick={d.name:d}
    for label,stamp in record["files"].items():
        assert label in ("geometry","coverage","costs","counts","shared","development")
        f=report/(label+".csv")
        assert digest(f)==stamp
        pick[f.name]=f
    for k,path,name in [("seal","fore","sealed"),("lock","orders","locked"),("split","split","manifest")]:
        file=committed/(path+tag)/(name+".json")
        doc=read(file,record[k])
        pick["proof/"+file.name]=file
        if k=="seal":
            assert doc["split"]==record["split"]and doc["locked"]==record["lock"]
        elif k=="lock":
            cost=file.with_name("costs.csv")
            assert digest(cost)==doc["training"]
            pick["proof/paths.csv"]=cost
            pilot=doc["pilot"]
        else:
            assert doc["pilot"]==pilot and doc["eligible"]==record["eligible"]
            for p,v in doc["panels"].items():
                s=file.with_name(p+"Sources.json")
                assert digest(s)==v["provenance"]
                pick["proof/"+s.name]=s
            mesh=file.with_name("mesh.json")
            assert digest(mesh)==doc["mesh_hash"]
            pick["proof/mesh.json"]=mesh
            q=committed/("pilot"+tag)/"pilot.json"
            assert digest(q)==pilot
            pick["proof/pilot.json"]=q
    assert len(record["tests_used"])==8
    for k,h in enumerate(record["tests_used"]):
        f=scores/str(k)/"ledger.json"
        m=read(f,h)
        assert m["seal"]==record["seal"]and m["draws"]==10000
        assert (m["clock"],m["tag"])==(("time","fixed")[k//4],("gap14","all","gap4","gap8")[k%4])
        for key in ("scores","comparisons","ledger"):
            u=f if key=="ledger"else f.with_name(key+".csv")
            if key!="ledger":assert digest(u)==m[key]
            pick[m["clock"]+"/"+m["tag"]+"/"+u.name]=u
    for key,f in pick.items():
        out=dest/key
        assert out.resolve().is_relative_to(dest.resolve())
        out.parent.mkdir(exist_ok=True,parents=True)
        if not out.is_file():
            with out.open("xb")as g:g.write(f.read_bytes())
        assert digest(out)==digest(f)
    print(tag,len(pick),"sealed files",receipt,flush=True)


if __name__=="__main__":release(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
