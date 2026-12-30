"""Are all-direction and finite-history optima tied in the H68 example?"""
from pathlib import Path
import numpy as np
import sys
from .grid68 import layout,source_book,NAMES
from .placement68 import requirements,charges,graphs,ranks,COUNT
from .finite68 import exact_table,decision,pad,pairs,STRENGTHS,DIM
from .registry import table,ar


def assess(g=14):
    plans=layout("Dispersive",g)
    sites,x,y=source_book("Dispersive",g)
    base,fee=charges(sites,x,y)
    common=[set.union(*q)for q in zip(*(requirements(row)for row in plans))]
    known,active=graphs(sites,x,y,set().union(*common))
    dim=ranks(common,known,active)[0]
    cheapest=fee[dim==15].min()
    assert g==14 and int(cheapest)==256
    masks=np.arange(COUNT)
    broad=masks[(dim==15)&(fee==cheapest)]
    assert len(broad)==192
    legal=masks[fee<=cheapest]
    paid=masks[fee==cheapest]
    assert len(legal)==2909 and len(paid)==1120
    per=[]
    for name,z in zip(NAMES,plans):
        _,_,lag,B=pairs(g,z)
        raw,index=np.unique(exact_table(sites,x,y,lag),axis=0,return_inverse=True)
        per.append((np.asarray([[[p,v] for _,p,v in
            [decision(pad(a),rho) for a in raw]] for rho in STRENGTHS])[:,index.ravel(),:],
            (B*B).sum()/(2.*DIM)))
    rows=[]
    for j,r in enumerate(STRENGTHS):
        for obj in ("SignedError","SquaredExcess"):
            if obj=="SignedError":
                values=np.asarray([q[j,:,0]for q,scale in per])
            else:
                values=np.asarray([q[j,:,1]*scale*r*r for q,scale in per])
            for how in ("Worst","Mean"):
                score=values.max(0)if how=="Worst"else values.mean(0)
                ind=legal[np.lexsort((legal,fee[legal],score[legal]))[0]]
                best=score[ind]
                best15=broad[np.argmin(score[broad])]
                opt=legal[score[legal]<=best*(1.+1.e-9)]
                diff=score[best15]-best
                same=(dim[opt]==15).sum()
                assert diff>=-1.e-16 and (same>0)==(score[best15]<=best*(1.+1.e-9))
                rows.append(dict(gap=g,base=base,budget=int(cheapest),rho=r,objective=obj,
                      criterion=how,minimum=best,mean_same_cost=score[paid].mean(),charge=int(fee[ind]),
                      finite_mask=format(ind,"04x"),finite_solutions=len(opt),
                      rank_min=int(dim[opt].min()),rank_max=int(dim[opt].max()),shared=int(same),
                      rank15_solutions=len(broad),rank15_mask=format(best15,"04x"),
                      best_rank15=score[best15],mean_rank15=score[broad].mean(),gap_to_best=diff,
                      fixed_rank15=score[0x008e],rank_selected=int(dim[ind])))
                print("trade",r,obj,how,"opt",len(opt),"dimension",dim[opt].min(),dim[opt].max(),
                      "tied",same,"values",best,score[best15],"r15 mean",score[broad].mean(),flush=True)
    return rows


def run(root):
    path=Path(root)/"joint_design.csv"
    table(path,assess())
    import io,zipfile
    dst=path.parent
    keys=("joint_design.csv",)
    f=dst/"comparison.json"
    ar.put(f,dict(sha256={k:ar.stamp(dst/k)for k in keys}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for name in keys:
            z.writestr(zipfile.ZipInfo(name),(dst/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("manifest.json"),f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    ar.write(dst.parent/("tradeoff68_"+h[:12]+".zip"),buf.getvalue())
    print("tradeoffs",h,len(buf.getvalue()),flush=True)


if __name__=="__main__":run(sys.argv[1])
