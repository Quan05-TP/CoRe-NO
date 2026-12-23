"""Condense all timed exploratory fits, preserving paired identities."""
import json,sys
from pathlib import Path
import numpy as np
from . import timed

SEEDS=(704731,899443)
def collect(src):
    steps={}
    for q in src.glob("*.json"):
        row=json.loads(q.read_bytes())
        if row["seed"]not in SEEDS or row["kind"]not in timed.ARMS or row["cap"]!=64:
            raise ValueError(q)
        if max(v[-1]for v in row["records"])>64:raise ValueError("cap")
        key=(row["kind"],row["seed"])
        if key in steps:raise ValueError(key)
        steps[key]=row
    return [steps[k,t]for k in timed.ARMS for t in SEEDS]

def entry(r):
    h=r["mechanism"]
    def at(panel,idx,measure):return 100.*h[panel+"_"+str(idx)][measure]["gain"]
    def depth(tag,i):return np.mean([at(p,i,tag+"_depth1to5")for p in ("Wave-Gauss","Wave-Layer")])
    a=np.mean(list(r["layout"].values()),0)
    return np.r_[r["steps"],r["selected"],a,depth("product",0),depth("second",0),
                     at("heating",0,"second_low_high"),at("heating",0,"second_high_low")]

def summarize(rows):
    def vals(k):return np.stack([entry(r)for r in rows if r["kind"]==k])
    return {k:vals(k).mean(0).tolist()for k in timed.ARMS}

def publish(src,dest):
    rows=collect(src)
    summary=summarize(rows)
    for k,v in summary.items():print("|"+k+"|"+"|".join(f"{x:.2f}"for x in v)+"|")
    lines=dict(fields="steps selected Layer Gauss Pressure Maze Ocean Heating outer_product depths low_to_high high_to_low".split(),
               means=summary,individual=rows)
    dest.write_bytes((json.dumps(lines,allow_nan=False,sort_keys=True)+"\n").encode())
if __name__=="__main__":publish(*map(Path,sys.argv[1:]))
