"""Post hoc support-range diagnostic. Never creates training features."""
from .hxldc_center import (Path,argparse,np,reference,load,LAYOUTS,SEEDS,SPECS)
import csv


def diagnostic(root,task):
    train,z,truth,sd,g=load(root,task)
    for design in LAYOUTS:
        rows=[]
        for seed in SEEDS:
            s=reference(train,seed,design)
            obs=s['y'].astype(float)
            lo=obs.min((0,1))
            hi=obs.max((0,1))
            err=(truth-np.clip(truth,lo,hi))/sd
            lower=np.sqrt(np.mean(err**2,axis=(1,2))).mean()
            for j in range(truth.shape[2]):
                x=obs[...,j]
                y=truth[...,j].astype(float)
                rows.append(dict(task=task,layout=design,seed=seed,channel=j,
                                 lower=float(lower),outside=float((err[...,j]!=0).mean()),
                                 floor=float(np.sqrt((err[...,j]**2).mean(1)).mean()),
                                 shift=float((y.mean()-x.mean())/sd[j]),
                                 center_spatial_sd=float(y.mean(0).std()/sd[j]),
                                 center_driver_sd=float(y.std(0).mean()/sd[j])))
        yield from rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    rows=[r for task in SPECS for r in diagnostic(a.root,task)]
    with a.out.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
