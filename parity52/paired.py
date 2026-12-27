"""Paired macro comparison for three sources, with a wave pairing sensitivity."""
from pathlib import Path
import sys
from threadpoolctl import threadpool_limits
import numpy as np
from . import audit as A,analysis as S,forward as F,statistics as Z


def inputs(home,report):
    first=None
    data={}
    for k in F.HELD:
        record=A.R.read(report/k/"manifest.json")
        meta,d=A.receive(home/("Summary52"+k+".zip"),record["digest"])
        assert meta["commitment"]==record["commitment"]
        assert k==meta["record"]["archive"]["archive"]
        if first is None:first=meta["record"]["training"]
        assert meta["record"]["training"]==first
        data[k]=d["cost"].reshape(2,8,3,len(S.IDS),-1)
    return data


def compare(data):
    draws=S.draw(np.random.default_rng(465378),8)
    normal={k:S.draw(np.random.default_rng(520100+j),Z.MULT[k][0])
            for j,k in enumerate(F.HELD)}
    out=[]
    for c,clock in enumerate(S.G.CLOCKS):
        for lag in range(3):
            for matched in (False,True):
                values=[]
                for k in F.HELD:
                    target="Inclusion" if matched and k=="Interface" else k
                    n=Z.MULT[target][0]
                    value=data[k][c,:,lag,:,:n]
                    values.append(S.paired(value,draws,normal[target]))
                sound=(values[0]+values[1])*.5
                # The per-panel clocks and all test records remain available.
                # The sensitivity pairing excludes only the unmatched 100th ID.
                macro=(sound+values[2]+values[3])/3.
                for tag,avg,panels,weights in [
                    ("Waves",sound,values[:2],[.5,.5]),
                    ("All",macro,values,[1./6,1./6,1./3,1./3])]:
                    base=dict(clock=clock,delay=lag,paired99=int(matched),panel=tag)
                    for name in ("same","size","intervention","variants","h50","strong","previous","originalPlusSize"):
                        # The union is a descriptive follow-up, not the reserved primary pool.
                        index=(S.POOLS["h50"]+S.POOLS["size"] if name=="originalPlusSize" else S.POOLS[name])
                        items=[S.leader(v,index)for v in panels]
                        leaders="|".join(v[0]for v in items)
                        envelope=sum(w*v[1]for w,v in zip(weights,items))
                        for rule,(winner,risk)in (("panel",(leaders,envelope)),("common",S.leader(avg,index))):
                            out.append(dict(**base,rule=rule,pool=name,winner=winner,
                                            **S.gain(avg[:,S.I],risk)))
                    for j,(_,name)in enumerate(S.IDS):
                        out.append(dict(**base,rule="fixed",pool="action",winner=name,
                                        **S.gain(avg[:,S.I],avg[:,j])))
    return out


if __name__=="__main__":
    path=Path(sys.argv[2])
    with threadpool_limits(1):
        rows=compare(inputs(Path(sys.argv[1]),path))
        S.write(path,"macro",rows)
        for r in rows:
            if r["pool"]=="same"and r["rule"]=="panel"and r["delay"]==0 and not r["paired99"]:print(r)
