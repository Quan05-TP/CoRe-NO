"""Same frozen Census, same six-action instrument locked to Even, three samples.

This post-hoc computation requires the original, checksummed per-window losses.
No training or acquisition. Run on a single A800 after the three full reports.
"""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from . import census_study as census, path_study as path, origin_study as origin
from . import horizon_stats as h
from .inference import design

COHORTS = (("55a",census),("56a",path),("57a",origin))
PANELS = ("Maze","Plume","Rolls")
SIZES = (100,20,24)
READERS = census.DESIGN.readers
DRAWS, SEED = 10000, 5803021
SUBSETS = {"Maze":(0,),"Plume":(1,),"Rolls":(2,),"Public":(0,1),"Macro":(0,1,2)}
EXTERNAL = census.compare("constant")[1]["ExternalAndKernel"]


def claims(root, digests):
    keys, checkpoints, plan, masters = {}, None, None, {}
    for (tag,study),expected in zip(COHORTS,digests):
        receipt = root/("brief"+tag)/"decision.json"
        assert ar.stamp(receipt)==expected
        q=ar.get(receipt)
        assert q["eligible"]
        split=root/("split"+tag)
        assert ar.stamp(split/"manifest.json")==q["split"]
        src=ar.get(split/"manifest.json")
        order=root/("orders"+tag)/"locked.json"
        assert ar.stamp(order)==q["lock"]
        lock=ar.get(order)
        assert ar.stamp(root/("fore"+tag)/"sealed.json")==q["seal"]
        assert lock["readers"]==list(study.DESIGN.models)
        stamps=[{n:r["reader"][n] for n in census.DESIGN.models} for r in lock["runs"]]
        assert len(stamps)==8 and (checkpoints is None or checkpoints==stamps)
        checkpoints=stamps
        p=[r["actions"] for r in lock["runs"]]
        assert plan is None or p==plan
        plan=p
        keys[tag]=q
        for name,size in zip(PANELS,SIZES):
            f=split/(name+"Sources.json")
            assert ar.stamp(f)==src["panels"][name]["provenance"]
            items=ar.get(f)
            assert {m["unit"] for m in items}==set(range(size))
            if name=="Plume":
                files=[]
                for k in range(size):
                    urls={m["info"]["url"] for m in items if m["unit"]==k}
                    assert len(urls)==1
                    files.append(next(iter(urls)))
                assert len(set(files))==size
                masters[tag]=files
    assert len(keys)==3 and len(digests)==3
    assert masters["55a"]==masters["57a"]
    assert not set(masters["55a"])&set(masters["56a"])
    return keys


def cluster(tag,p):
    if tag=="57a" and p=="Plume":
        return "55aPlume"
    return tag+p


def verified_file(root,tag,q,tick,gap,p,code):
    i=4*h.CLOCKS.index(tick)+h.SETS.index("gap"+str(gap))
    folder=root/("risk"+tag)/str(i)
    assert ar.stamp(folder/"ledger.json")==q["tests_used"][i]
    ledger=ar.get(folder/"ledger.json")
    assert ledger["seal"]==q["seal"] and ledger["slots"][p]==code
    assert ar.stamp(folder/"scores.csv")==ledger["scores"]
    with (folder/"scores.csv").open() as f:
        m={b["method"]:b for b in csv.DictReader(f) if b["view"]=="constant" and b["panel"]==p}
    return np.asarray([[float(m[n][k]) for n in READERS]for k in
                       ["spatial"]+["seed"+str(j) for j in range(8)]]),np.array([float(m[n]["full"])for n in READERS])


def contrasts(a,panel,tick,gap):
    # a[cohort,panel,draw,reader,metric]. Comparator minimization is
    # *inside* the two averages for the flexible envelopes.
    z=a.mean((0,1))
    names=READERS
    j=int(np.argmin(z[0,1:,0]))+1
    groups={"Envelope":names[1:],"ExternalAndKernel":EXTERNAL,
            "BestShared":(names[j],),**{n:(n,) for n in names[1:]}}
    point=z[0,0,0]
    for label,group in groups.items():
        ids=[names.index(n)for n in group]
        if label=="BestShared":
            b=z[:,1:].min(1)
        elif len(ids)>1:
            b=np.take(a,ids,axis=3).min(3).mean((0,1))
        else:
            b=z[:,ids[0]]
        assert (b>0).all()
        gain=100.*(1.-z[:,0,0]/b[:,0])
        ratio=z[:,0,1]/b[:,1]
        l,u=np.quantile(gain[9:],[.025,.975])
        v=np.quantile(ratio[9:],.975)
        yield dict(gap=gap,tick=tick,panel=panel,method=names[0],rank=1+int((z[0,:,0]<point).sum()),
                   total=len(names),best=names[j],reference=label,spatial=point,other=b[0,0],
                   gain_pc=gain[0],lo_pc=l,hi_pc=u,wins=int((gain[1:9]>0).sum()),
                   full=z[0,0,1],full_ratio=ratio[0],hi_full=v)


def run(root,where,digests):
    h.configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    assert READERS[0]=="Census" and len(READERS)==46
    keys=claims(root,digests)
    sizes={cluster(t,p):n for t,_ in COHORTS for p,n in zip(PANELS,SIZES)}
    assert len(sizes)==8
    w=design(DRAWS,SEED,count=8,sizes=sizes)
    result,detail=[],[]
    for tick in h.CLOCKS:
        results={g:[]for g in h.GAPS}
        for tag,study in COHORTS:
            q=keys[tag]
            index=[study.DESIGN.readers.index(n)for n in READERS]
            for p,n in zip(PANELS,SIZES):
                x,code=h.load(root/("reduce"+tag),p,tick,q["seal"],study.POLICIES)
                assert np.array_equal(np.unique(x["unit"]),np.arange(n))
                error,y,aux=h.collapse(x,x["unit"],"constant")
                del x
                for gap in h.GAPS:
                    z=h.risk(w,cluster(tag,p),(error[:,:,:,index],y,aux),
                             [h.GAPS.index(gap)],"cuda")
                    expected,full=verified_file(root,tag,q,tick,gap,p,code)
                    np.testing.assert_allclose(z[:9,:,0],expected,rtol=2.e-11,atol=2.e-12)
                    np.testing.assert_allclose(z[0,:,1],full,rtol=2.e-11,atol=2.e-12)
                    assert z.shape==(DRAWS+9,len(READERS),2)
                    np.testing.assert_allclose(z[:,READERS.index("Zero"),0],1.,rtol=2.e-11,atol=2.e-12)
                    results[gap].append(z)
                    for j,name in enumerate(READERS):
                        detail.append(dict(cohort=tag,tick=tick,panel=p,gap=gap,method=name,
                                      rank=1+int((z[0,:,0]<z[0,j,0]).sum()),spatial=z[0,j,0],full=z[0,j,1]))
                print(tick,tag,p,flush=True)
        for gap in h.GAPS:
            a=np.array(results.pop(gap)).reshape(3,3,9+DRAWS,len(READERS),2)
            for p,ids in SUBSETS.items():
                chunk=a[:,list(ids)]
                result.extend(contrasts(chunk,p,tick,gap))
    h.rows(where/"comparisons.csv",result)
    h.rows(where/"cohorts.csv",detail)
    ar.put(where/"checked.json",dict(decisions=digests,draws=DRAWS,prng=SEED,
                   readers=READERS,files={s:ar.stamp(where/s)for s in ("comparisons.csv","cohorts.csv")}))
    print("end",ar.stamp(where/"checked.json"),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
