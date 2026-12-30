"""Artificial timing, endpoint construction and rule checks, without test data."""
import sys
import torch
from reach53.budget import configure
from . import service69 as svc, report69 as report, statistics69 as st
from .book69 import bank,policy,adapt,GAPS,TICKS


def check_gates():
    effects=[]
    fail=None
    for g in GAPS:
        for t in TICKS:
            for scheme in st.SCHEMES:
                for v in st.VIEWS:
                    names=st.names(v)
                    z=torch.rand((4,12,len(names),2),dtype=torch.double)+1.
                    z[:,:,0]=.5
                    _,rows,_=st.compare(v,t,g,scheme,z)
                    assert len(rows)==6*(len(st.subsets(v))+2)
                    effects.extend(rows)
                    if g==14 and v=="decision" and scheme=="Operator":
                        fail=next(r for r in rows if r["reference"]=="WithinHole"and r["panel"]=="Article")
    ok,checks=report.assess(effects)
    assert all(v["passed"]for v in ok.values())and all(q["passed"]for q in checks)
    fail["low"]=0.
    bad,recheck=report.assess(effects)
    assert bad["4"]["passed"]and not bad["14"]["passed"]
    assert sum(1-q["passed"] for q in recheck)==1
    print("gates",len(checks),len(effects),flush=True)


def test(device):
    configure()
    torch.manual_seed(69439)
    check_gates()
    bases={k:bank.match68.factory(k).eval().to(device) for k in svc.READERS}
    heads={k:adapt.Readout(k).eval().to(device) for k in svc.HEADS}
    policies={k:policy.Decision(k).eval().to(device)for k in svc.POLICIES}
    rows=svc.measure(3,bases,heads,policies,device,(1,2),(1,5),2)
    detail,agg=svc.summary(rows,1,8,2)
    assert len(detail)==len(agg)
    print("timing checks",len(detail),flush=True)


if __name__=="__main__":test(sys.argv[1]if len(sys.argv)>1 else "cpu")
