"""Post-score weight swap over every other trajectory in the same panel and seed."""
import sys
import json
from pathlib import Path
import numpy as np
from . import score
from evolve import panel


def losses(v, y, w):
    if len(v)<2 or v.shape[:2]!=w.shape or len(v)!=len(y):
        raise ValueError("expected at least two aligned distributions")
    pred = np.einsum("ikd,jk->ijd",v,w,optimize=True)
    loss = np.sqrt(((pred-y[:,None])**2).mean(-1))
    own = loss.diagonal()
    swapped = (loss.sum(1)-own)/(len(y)-1)
    return own.mean(),swapped.mean()


def run(base,pin):
    if score.seal(base)!=pin:
        raise ValueError("seal")
    rows=[]
    for t in score.query.TASKS:
        raw=base/"labels"/(t+".test.npz")
        if json.loads(raw.with_name(t+".source.json").read_bytes())["splits"]["test"]["sha256"]!=panel.sha(raw):
            raise ValueError(t)
        with np.load(raw) as a:
            y=a["y"].astype(float)
        for slot in score.SLOTS:
            f,obj = score.receipt(base,t,slot)
            with np.load(f) as b:
                for arm in ("NewBranch","PlusBranch","PlusNoProbe"):
                    for kind in ("Selected","Updated"):
                        key=arm+("Updated" if kind=="Updated" or obj["weights"][arm]["selected_step"] else "Initial")
                        p,w=b[key+"_p"],b[key+"_w"]
                        for metric in ("field","change"):
                            def project(z):
                                if metric=="change":
                                    return z[...,1,:]-z[...,0,:]
                                return z.reshape(*z.shape[:-2],200)
                            own,swapped=losses(project(p),project(y),w)
                            rows.append(dict(task=t,arm=arm,kind=kind,metric=metric,seed=slot,
                                             own=own,swapped=swapped))
    score.table(base/"swap.csv",rows)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
