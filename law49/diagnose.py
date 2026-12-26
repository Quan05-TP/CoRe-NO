"""Exploratory replays. Check the grade gaps with the nominated weights fixed."""
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from . import analysis as S,audit as A


def evaluate(base,output):
    rows=[]
    for tag in ("Archive","Stages","Solar","Room","Plate","Single","Diffuse"):
        f=base/("Summary49"+tag+".zip")
        m=A.R.read(output/tag/"manifest.json")
        h,d=A.receive(f,m["digest"])
        t=S.Study(tag,h["index"],d)
        assert m["commitment"]==h["commitment"]
        for c,clock in enumerate(S.G.CLOCKS):
            for j in range(3):
                x=d["cost"][c,:,:,j].reshape(8,len(S.IDS),-1)
                units=[S.paired(x[:,:,i:k],t.seeds,t.draws.get(n))
                       for n,i,k in zip(t.mult,t.starts,t.starts[1:])]
                tests=[(a,[u],[1.])for a,u in zip(t.panel,units)]
                if tag=="Archive":tests.append(("Combined",units,[.5,.25,.25]))
                if tag=="Stages":tests.append(("Movies",units,[.5,.5]))
                for panel,values,weights in tests:
                    for pool in ("same","strong"):
                        target=sum(w*S.leader(u,S.POOLS[pool])[1]for w,u in zip(weights,values))
                        for name in (S.F.PROPOSAL,"Unblocked","NoCurve","NoBank","LearnedOnly","NoLearned",
                                     "NoEvidence","NoRay","OpenFlow","SingleGain"):
                            i=S.IDS.index(("Cross",name))
                            a=sum(w*u[:,i]for w,u in zip(weights,values))
                            rows.append(dict(panel=panel,delay=j,clock=clock,pool=pool,
                                             action=name,**S.gain(a,target)))
    S.write(output,"replay",rows)


if __name__=="__main__":
    with threadpool_limits(1):
        evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
