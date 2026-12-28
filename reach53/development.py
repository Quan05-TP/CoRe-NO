"""Reconstruct development tables from the historical study archives."""
from pathlib import Path
import json
import zipfile
import sys
import numpy as np

from .archive import stamp,put
from .tables import export
from .diagnose import explain

FILES={
    "flow":("Flow53v1","warm53f",224),
    "numerical":("Numeric53v1","warm53g",168),
    "design":("Gain53v1","warm53h",48),
    "phase":("Phase53v1","warm53i",160),
    "relay":("Relay53final","warm53j",104),
    "pulse":("Pulses53final","warm53k",40),
}
PANELS=("Inclusion","Interface","Buoyant")
SETTINGS=("fixed","time")


def archive(root,key):
    name,base,expected=FILES[key]
    f=root/(name+".zip")
    arms={}
    with zipfile.ZipFile(f)as z:
        for path in sorted(z.namelist()):
            if not(path.startswith(base+"/")and path.endswith(".json")):continue
            entry=json.loads(z.read(path))
            if "stats" not in entry:continue
            m=entry["stats"]["model"]
            suffix=path[len(base)+1:]
            tag=suffix.split("/")[0]if "/"in suffix else "all"
            table=arms.setdefault((tag,m),{})
            slot=int(path[-6])
            assert slot not in table and path.endswith(f"{m}{slot}.json")
            table[slot]=entry
    assert len(arms)*8==expected and all(set(t)==set(range(8))for t in arms.values())
    proof=dict(sha=stamp(f),runs=expected,clocks=list(SETTINGS),arms=[])
    for (tag,m),d in arms.items():
        for slot,row in d.items():
            s=row["stats"]
            assert s["used"]["fixed"][0]==s["steps"] and s["used"]["time"][1]<=s["limit"]
            assert np.isfinite(s["final_loss"])
        proof["arms"].append([tag,m])
    return arms,proof


def reader_table(groups):
    for key in ("flow","numerical","relay","phase"):
        for (tag,m),d in groups[key].items():
            panels=PANELS+(("Layer",)if key=="relay"else())
            for tick in SETTINGS:
                for slot,r in d.items():
                    q=r["scores"][tick]
                    for name in panels:
                        if key=="phase":
                            def scores(k):
                                a=explain(q[name][k])
                                return a["rms"][3],a["rms"][4]
                            spa,full=scores("all")
                            far,far_full=scores("14")
                        else:
                            full,spa=q[name+"/all"]
                            far_full,far=q[name+"/far"]
                        yield (key,tag,m,tick,slot,name,spa,full,far,far_full)


def early_decision(groups):
    for (tag,m),d in groups["design"].items():
        for tick in SETTINGS:
            for slot,r in d.items():
                q=r["results"][tick]["values"]
                for name,item in q.items():
                    base=item["self"]["Denom"]
                    for reader in ("self","cross"):
                        if reader not in item:continue
                        for k,v in item[reader].items():
                            if k!="Denom":yield (m,tick,slot,name,reader,k,v/base)


def pulse_table(groups):
    for (tag,m),d in groups["pulse"].items():
        for tick in SETTINGS:
            for slot,r in d.items():
                for setting,q in r["results"][tick].items():
                    for k,(v,h,b)in q["policies"].items():
                        yield (m,tick,slot,setting,k,q["count"],v/q["denom"],h,b)


def run(root,dest):
    groups={}
    receipt={}
    for key in FILES:
        groups[key],receipt[key]=archive(root,key)
    export(dest/"readers.csv",("study","source","method","clock","slot","panel","spatial",
                              "full","far_spatial","far_full"),reader_table(groups))
    export(dest/"paired.csv",("method","clock","slot","panel","reader","policy","cost"),
           early_decision(groups))
    export(dest/"pulses.csv",("method","clock","slot","setting","policy","n","cost",
                             "hits","hit_both"),pulse_table(groups))
    for key in ("readers","paired","pulses"):receipt[key+".csv"]=stamp(dest/(key+".csv"))
    put(dest/"archives.json",receipt)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:3]))
