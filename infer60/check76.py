"""Verify every interval endpoint change and make new decision tables."""
from pathlib import Path
from collections import defaultdict
import sys
from .registry import ar,table
from .report import read
from .report69 import archive
from .report76 import judge
from .interval76 import ROOT


def compare(home):
    allrows=[]
    for group in ("field","external","replay"):
        new=home/ROOT/group
        old=home/"report76a"/group
        def rows(src,name):
            f=src/(name+".csv")
            return list(read(f,ar.stamp(f)))
        old_fx=rows(old,"effects")
        new_fx=rows(new,"effects")
        for k in ("ranks","seeds"):
            assert rows(new,k)==rows(old,k)
        omit=("ratio_high","high")
        def stable(r):return {k:v for k,v in r.items()if k not in omit}
        assert len(old_fx)==len(new_fx)
        for a,b in zip(old_fx,new_fx):
            assert stable(a)==stable(b)
            assert all(float(b[k])<=float(a[k])+1.e-14 for k in omit)
        ca=rows(old,"mean_calibration")
        for r in ca:
            if r["accept_cost"]!="":r["accept_cost"]=float(r["accept_cost"])
        criteria=judge(group,dict(effects=new_fx,mean_calibration=ca))
        before=rows(old,"criteria")
        assert len(criteria)==len(before)
        flips=0
        for u,v in zip(before,criteria):
            assert all(str(v[k])==u[k]for k in v if k not in ("value","passed"))
            flips+=int(v["passed"]!=int(u["passed"]))
        print("updated",group,len(criteria),"flips",flips)
        for row in criteria:allrows.append(dict(group=group,**row))
        for r in new_fx:
            if (r["view"]=="paid"and r["gap"]=="14"and r["reference"]=="Envelope"
                    and r["clock"]=="fixed"):
                print(group,r["panel"],*[round(float(r[k]),5)for k in ("center","gain","low","high")])
    out=home/ROOT/"check"
    table(out/"criteria.csv",allrows)
    archive(home,out,["criteria.csv"],"interval76_")


if __name__=="__main__":compare(Path(sys.argv[1]))
