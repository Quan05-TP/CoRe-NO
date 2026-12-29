"""Replication of an existing development screen. Never used as held-out evidence."""
import random,sys
from pathlib import Path
import torch
import numpy as np
from . import wavelength as w
from . import compass_dev as d
from .span_score import rows
from .cut_plan import read

SEEDS=(545203,545213,545221,545231)
PLAN=("Wavelength","NoContrast","FixedLoss","RelayPlain","NoProductFocus","EdgeOnly",
      "UnitLength","HalfWeight")
SOURCE="de02b76b579e423f51bf423906fe7d968b7bdaccec9df5a377936d19deac2c62"
CLOCKS=("time","fixed")


def order(seed):
    names=list(PLAN)
    random.Random(96*seed+21).shuffle(names)
    return names


def replicate(folder,cut):
    d.configure()
    torch.cuda.set_per_process_memory_fraction(.39)
    folder.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        names=order(seed)
        d.train(folder,seed,names,50.,8192,w.build)
        f=folder/("waves"+str(seed)+".json")
        if not f.exists():d.archive.put(f,d.evaluate(folder,seed,names,cut,w.build))


def verify(folder,seed):
    path=folder/f"waves{seed}.json"
    doc=d.archive.get(path)
    assert doc["seed"]==seed and doc["exploratory"] and doc["inputs"]==d.REF
    assert set(doc["rows"])==set(PLAN)
    source,limit,steps,draw,lr,batch=doc["design"]
    assert (source,limit,steps,lr,batch)==(SOURCE,50.,8192,.00054,128)
    h={}
    for k in PLAN:
        p=folder/f"{k}{seed}.pt"
        r=d.archive.get(p.with_suffix(".json"))
        h[k]=d.archive.stamp(p)
        a=r["stats"]
        assert (r["file"],r["training"],a["draw"])==(h[k],source,draw)
        assert (a["model"],a["seed"],a["used"])==(k,seed,doc["training"][k])
        assert a["used"]["fixed"][0]==steps and a["used"]["time"][1]<=limit
    proof=dict(seed=seed,order=order(seed),scores=d.archive.stamp(path),models=h,draw=draw)
    return doc,proof


def export(folder,out):
    table=[]
    ledger=[]
    for seed in SEEDS:
        doc,entry=verify(folder,seed)
        ledger.append(entry)
        for name in order(seed):
            for t in CLOCKS:
                steps,seconds=doc["training"][name][t]
                for p in d.PANELS:
                    for g in ("0","4","8","14"):
                        v=doc["rows"][name][t][p][g]
                        table.append(dict(seed=seed,method=name,clock=t,panel=p,gap=int(g),
                                          steps=steps,seconds=seconds,**v))
    rows(out/"replicates.csv",table)
    d.archive.put(out/"repeats.json",dict(development=True,source=SOURCE,cut=d.REF,
                  recipe=dict(steps=8192,limit=50.,lr=.00054,batch=128),fits=ledger))


@torch.inference_mode()
def intervals(folder,cut,out,dev):
    """Fresh reduction of the far predictions with native pitch or interval."""
    torch.set_num_threads(2)
    assert d.archive.stamp(cut/"manifest.json")==d.REF
    panel={}
    for k in ("Rolls","Wave"):
        y=d.archive.load(cut/(k+"Answer.npz"),d.archive.get(cut/"manifest.json")[k]["targets"])["target"]
        x=np.stack([v for v,m in d.packets(cut,k)])[8:]
        assert all(l.gap==14 for l in d.PRIMARY[8:])
        pub=torch.from_numpy(x.reshape(-1,84)).to(dev)
        panel[k]=y.astype("d"),pub,read(cut,k)["scale"]
    table=[]
    for seed in SEEDS:
        doc,_=verify(folder,seed)
        for name in PLAN:
            st=torch.load(folder/f"{name}{seed}.pt",map_location="cpu",weights_only=True)
            m=w.build(name).eval().to(dev)
            for t in CLOCKS:
                m.load_state_dict(st[t])
                for k,(y,pub,scale) in panel.items():
                    p=torch.cat([m(v)[:,0]for v in pub.split(512)]).cpu().numpy().reshape(4,-1,16).astype("d")
                    e=d.loss(p-y)
                    l=d.loss(y)
                    ratio=e.sum((0,1))/(4*l.sum(0))
                    assert abs(ratio[0]-doc["rows"][name][t][k]["14"]["spatial"])<1.e-5
                    for z in sorted(set(scale)):
                        mask=scale==z
                        for step in (0,1,2):
                            lay=list(range(4))if not step else[step-1,step+1]
                            v=e[lay][:,mask].sum((0,1))/(len(lay)*l[mask].sum(0))
                            a=d.align(d.decompose(y[mask],p[lay][:,mask]).sum((0,1)))
                            table.append(dict(seed=seed,method=name,clock=t,panel=k,scale=int(z),step=step,
                                              spatial=v[0],full=v[1],cosine=a["cosine"][1],first=a["risk"][1]))
        print("checked",seed,flush=True)
    rows(out/"repeated_intervals.csv",table)


if __name__=="__main__":
    root,cut,report=map(Path,sys.argv[2:5])
    if sys.argv[1]=="train":replicate(root,cut)
    elif sys.argv[1]=="report":
        export(root,report)
        intervals(root,cut,report,sys.argv[5]if len(sys.argv)>5 else "cpu")
    else:raise ValueError("train or report")
