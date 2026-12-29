"""Exploratory screen. The CUT rows have been used before.

Run from the checkout with python -m reach53.compass_dev train RUN
then python -m reach53.compass_dev score RUN --data PATH_TO_CUT.
All models use the same device and source simulation draws.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from . import archive
from .budget import configure, purge, fit, digest
from .schedule import bank, snapshot, make_shard
from .compass import ARMS, CONTROLS
from .wavelength import build, ARMS as WAVE
from .witness_plan import packets
from .metrics import loss, decompose, align
from .geometry import PRIMARY

PANELS=("Wave","Rolls","Plume","Gas")
REF="5be8320d458f3e5a3d25f3e48ac31ccb085efd41c4669f34d90d389faae7839d"


def train(folder,seed,names,limit,steps,builder=build):
    banks=folder.parent/"banks"
    for i in range(8):make_shard(banks,10,i,blocks=8,count=32)
    data=bank(banks,10,count=32)
    sha=digest(data)
    print("data",len(data),sha,flush=True)
    # Warm up kernels, graph capture, optimizer, etc.
    warm=fit("Lift",data,610833,limit=8.,steps=128)
    del warm
    for name in names:
        purge()
        path=folder/(name+str(seed)+".json")
        state=path.with_suffix(".pt")
        if path.exists():
            rec=archive.get(path)
            assert rec["file"]==archive.stamp(state) and rec["training"]==sha
            stats=rec["stats"]
            assert (stats["limit"],stats["steps"])==(limit,steps)
            continue
        net,stats,states=fit(name,data,seed,lr=.00054,limit=limit,steps=steps,
                             batch=128,factory=builder)
        saved=snapshot(state,states)
        archive.put(path,dict(stats=stats,training=sha,file=saved))
        print(name,stats["used"],flush=True)
        del net, states


def scores(y,pred):
    """Equal layout frequency. Ratios of summed window RMS, not a fit on errors."""
    assert pred.shape==(12,len(y),16)
    stats=decompose(y,pred).sum(1)
    ans={}
    for block in (0,4,8,14):
        mask=np.array([block in (0,l.gap) for l in PRIMARY])
        summary=stats[mask].sum(0)
        a=align(summary)
        ratios=loss(pred[mask]-y).sum((0,1))/(mask.sum()*loss(y).sum(0))
        np.testing.assert_allclose(ratios[:2],a["risk"][3:5],rtol=1.e-9)
        ans[str(block)]=dict(spatial=float(ratios[0]),full=float(ratios[1]),
                             first=a["risk"][1],rest=a["risk"][2],
                             cosine=a["cosine"][1],amplitude=a["amplitude"][1])
    return ans


def readers(root):
    assert archive.stamp(root/"manifest.json")==REF
    public={}
    for panel in PANELS:
        obs=np.stack([x for x,m in packets(root,panel)])
        assert obs.shape[2]==84
        public[panel]=torch.as_tensor(obs,device="cuda").flatten(0,1)
    return public


@torch.inference_mode()
def evaluate(folder,seed,names,root,builder=build):
    data=readers(root)
    rows={}
    design=set()
    for name in names:
        path=folder/(name+str(seed)+".json")
        state=path.with_suffix(".pt")
        rec=archive.get(path)
        assert archive.stamp(state)==rec["file"]
        r=rec["stats"]
        design.add((rec["training"],r["limit"],r["steps"],r["draw"],r["lr"],r["batch"]))
        assert (name,seed)==(r["model"],r["seed"]) and len(design)==1
        net=builder(name).eval().cuda()
        st=torch.load(state,map_location="cpu",weights_only=True)
        rows[name]={}
        for tick in ("time","fixed"):
            net.load_state_dict(st[tick])
            pred={}
            for p,v in data.items():
                out=torch.cat([net(x)[:,0] for x in v.split(512)])
                pred[p]=out.view(12,-1,16).cpu().numpy().astype("d")
            result={}
            for p,yhat in pred.items():
                h=archive.get(root/"manifest.json")[p]["targets"]
                y=archive.load(root/(p+"Answer.npz"),h)["target"].astype("d")
                result[p]=scores(y,yhat)
            s=r["used"][tick]
            print(name,tick,s[0],*[round(result[p]["0"]["spatial"],5)
                                    for p in PANELS],flush=True)
            rows[name][tick]=result
        del net
    return dict(rows=rows,design=list(design)[0],seed=seed,inputs=REF,
                exploratory=True,training={n:archive.get(folder/(n+str(seed)+".json"))["stats"]["used"]
                                           for n in names})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","score"])
    parser.add_argument("folder",type=Path)
    parser.add_argument("--models",nargs="+",default=CONTROLS+ARMS,choices=CONTROLS+ARMS+WAVE)
    parser.add_argument("--table",default="score",choices=["score","waves"])
    parser.add_argument("--seed",type=int,default=545171)
    parser.add_argument("--limit",type=float,default=50.)
    parser.add_argument("--steps",type=int,default=8192)
    parser.add_argument("--data",type=Path)
    args=parser.parse_args()
    configure()
    torch.cuda.set_per_process_memory_fraction(.39)
    args.folder.mkdir(parents=True,exist_ok=True)
    if args.mode=="train":
        train(args.folder,args.seed,args.models,args.limit,args.steps)
    else:
        if args.data is None:parser.error("--data required for scoring")
        doc=evaluate(args.folder,args.seed,args.models,args.data)
        archive.put(args.folder/f"{args.table}{args.seed}.json",doc)


if __name__=="__main__":main()
