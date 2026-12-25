"""Depth and phase diagnostics on the already released H29 data."""
import csv
import numpy as np
import torch
from inverse29 import plan as A,custody
from . import learn,propagation as G


@torch.no_grad()
def evaluate(folder,base,choices,dest):
    torch.set_num_threads(1)
    x,r=custody.blocks(base/"records","observed")
    y,s=custody.blocks(base/"records","sealed")
    assert r==s and np.array_equal(x[A.ORDER],np.load(base/"external29"/(A.MODE+".npy")))
    truth=G.feature(y)
    rows=[]
    for scheme,key,seeds in choices:
        for seed in seeds:
            stat,data=torch.load(folder/scheme/f"{seed}_{key}.pt",map_location="cpu",weights_only=True)
            net=learn.model(key)[0]
            net.load_state_dict(data,strict=True)
            net.eval()
            z=torch.as_tensor(x,dtype=torch.float32)
            v=torch.cat([net.forecast(t)[0]for t in z.split(128)]).numpy()
            terms=G.measured(truth,v)
            for panel,ix in A.GROUPS.items():
                for j,u in enumerate(terms[ix].mean(0),1):
                    rows.append(dict(scheme=scheme,model=key,seed=seed,panel=panel,
                                     depth=j,**G.report(u)))
            print("depths",key,seed,len(rows),flush=True)
    with dest.open("w",newline="",encoding="utf8")as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
