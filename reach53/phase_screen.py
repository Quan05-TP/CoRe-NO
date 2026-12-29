"""Paired CUT development screen, using the exact scale replication draws."""
from pathlib import Path
import sys
import random
import torch
from . import compass_dev as d
from .phase_reader import ARMS, BASES, build
from .scale_repeat import SEEDS, SOURCE, verify, CLOCKS
from .span_score import rows


def order(seed):
    a=list(ARMS)
    random.Random(seed*87+375).shuffle(a)
    return a


def run(home,cut):
    d.configure()
    torch.cuda.set_per_process_memory_fraction(.39)
    root=home/"phase"
    root.mkdir(exist_ok=True)
    for seed in SEEDS:
        ref,_=verify(home/"replicate",seed)
        arms=order(seed)
        d.train(root,seed,arms,50.,8192,build)
        f=root/f"waves{seed}.json"
        if not f.exists():
            doc=d.evaluate(root,seed,arms,cut,build)
            assert list(doc["design"])==ref["design"]
            d.archive.put(f,doc)
        else:assert d.archive.get(f)["design"]==ref["design"]


def export(home,out):
    root=home/"phase"
    table=[]
    ledger=[]
    for seed in SEEDS:
        ref,prev=verify(home/"replicate",seed)
        f=root/f"waves{seed}.json"
        doc=d.archive.get(f)
        assert doc["seed"]==seed and doc["exploratory"] and doc["inputs"]==d.REF
        assert set(doc["rows"])==set(ARMS) and doc["design"]==ref["design"]
        info=dict(seed=seed,order=order(seed),scores=d.archive.stamp(f),
                  previous=prev["scores"],draw=prev["draw"],models={})
        for name in ARMS+BASES:
            src=doc if name in ARMS else ref
            if name in ARMS:
                path=root/f"{name}{seed}.pt"
                rec=d.archive.get(path.with_suffix(".json"))
                t=rec["stats"]
                sha=d.archive.stamp(path)
                assert (rec["file"],rec["training"],t["draw"])==(sha,SOURCE,prev["draw"])
                assert (t["model"],t["seed"],t["used"])==(name,seed,doc["training"][name])
                assert t["used"]["fixed"][0]==8192 and t["used"]["time"][1]<=50.
            else:sha=prev["models"][name]
            info["models"][name]=sha
            for tick in CLOCKS:
                n,s=src["training"][name][tick]
                for p in d.PANELS:
                    for gap in (0,4,8,14):
                        v=src["rows"][name][tick][p][str(gap)]
                        table.append(dict(seed=seed,method=name,clock=tick,panel=p,gap=gap,
                                          updates=n,seconds=s,**v))
        ledger.append(info)
    out.mkdir(parents=True,exist_ok=True)
    rows(out/"phases.csv",table)
    d.archive.put(out/"archive.json",dict(exploratory=True,training=SOURCE,inputs=d.REF,
                  runs=ledger,arms=ARMS,reused=BASES))


if __name__=="__main__":
    {"train":run,"export":export}[sys.argv[1]](Path(sys.argv[2]),Path(sys.argv[3]))
