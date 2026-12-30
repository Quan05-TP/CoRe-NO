"""Post-score descriptive uncertainty for independent fresh79 trajectories."""
from pathlib import Path
from .registry import table,SLOTS
from .report import read
from .report69 import archive
import numpy as np
from scipy.stats import beta


def main():
    root=Path("fresh79a")
    dest=Path("interval79a")
    rows=[r for i in SLOTS for r in read(root/f"unit{i}.csv")]
    rng=np.random.default_rng(79566821)
    output=[]
    for p in ("ZK","Cattaneo"):
        data=[r for b in range(3) for r in rows if r["record"]==p and int(r["width"])==b]
        assert len(data)==144
        for i in range(3):assert sum(int(x["width"])==i for x in data)==48
        w=rng.multinomial(48,[1./48]*48,size=(10000,3)).reshape(-1,144)
        w=np.vstack((np.ones(144),w))
        arr=lambda k:np.array([float(x[k])for x in data])
        t=w@arr("target")
        ratio=lambda k:(w@arr(k))/t
        fit,ora,default=map(ratio,("reject","oracle","first_reject"))
        trials=arr("first_offset")>=.001
        flag=arr("loss_first")>=1.
        assert (flag==trials).all()
        n=int(trials.sum())
        for tag,y in (("recovered",fit),("known",ora),("abstain_first",default),
                      ("excess_known",fit-ora),("gain_vs_abstain_first",100*(1-fit/default))):
            lo,hi=np.quantile(y[1:],[.025,.975])
            output.append(dict(record=p,metric=tag,value=y[0],low=lo,high=hi,events=n,
                cp_lower_iid=beta.ppf(.025,n,1),draws=10000))
            print(p,tag,*[round(v,7)for v in (y[0],lo,hi)],n,round(beta.ppf(.025,n,1),5))
    table(dest/"summary.csv",output)
    archive(Path("."),dest,["summary.csv"],"interval79_")


if __name__=="__main__":main()
