"""Publish verifiable extracts of scored runs, never weights or observations."""
from pathlib import Path
import csv,io,sys
import numpy as np
from .archive import stamp,get,put,write
from . import protocol as p

H="97eeecae3fe02464d90420a72bac645cee902b1b8f90fe7319a54aaae178135e"
A="405b5d59a44dfbb2174a40863c2bf6fbb3c1c1da36a4bcea2f606c556e40a5df"


def csv_rows(file):
    with file.open(encoding="utf-8",newline="")as f:return list(csv.DictReader(f))


def record(path,rows):
    b=io.StringIO(newline="")
    w=csv.DictWriter(b,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write(path,b.getvalue().encode())


def require(root,paired=False):
    main=root/"results53a"
    aux=root/"auxout53a"
    costs=root/"costs/costs.json"
    r=get(main/"record.json")
    assert r["seal"]==H and r["draws"]==10000 and r["seed"]==p.RESAMPLE
    assert get(costs)["primary"]==H and get(costs)["secondary"]==A
    assert get(aux/"additional.json")["primary"]==H and get(aux/"additional.json")["supplement"]==A
    for name,digest in r["files"].items():
        path=main/name
        if path.suffix==".npz"and not paired and not path.exists():continue
        assert stamp(path)==digest,path
    return main,aux


def method_table(path,endpoint,metric):
    rows=csv_rows(path/"risks.csv")
    pairs={n:{}for n in p.NAMES+("Macro",)}
    for row in rows:
        if row["endpoint"]==endpoint:
            assert row["model"]not in pairs[row["panel"]]
            pairs[row["panel"]][row["model"]]=float(row[metric])
    for name,x in pairs.items():
        assert len(x)==len(p.ALL)and set(x)==set(p.ALL)
        assert np.isfinite(list(x.values())).all()
        for k,v in x.items():
            if name=="Macro":
                assert abs(sum(pairs[s][k]*w for s,w in zip(p.NAMES,p.WEIGHTS))-v)<1.e-7*max(1.,v)
    return pairs


def rankings(folder):
    out=[]
    for tick in p.MILESTONES:
        for what in ("main","far","shift","long","forecast1","forecast2","noisy","missing","cross"):
            for metric in ("spatial","full"):
                panels=method_table(folder/tick,what,metric)
                for panel,stats in panels.items():
                    for m in (p.NOMINEE,p.CHALLENGER,"Lift"):
                        z=stats[m]
                        best=sorted((a,k)for k,a in stats.items()if k!=m)
                        winner=best[0][1]
                        second=best[1][1]
                        mark=lambda v:100*(1.-z/v)if v>0 else ""
                        rec=dict(clock=tick,task=what,metric=metric,system=panel,reader=m,
                                 loss=z,rank=1+sum(a<z for a,k in best),count=len(stats),
                                 best=winner,best_loss=best[0][0],gain=mark(best[0][0]),
                                 next_rival=second,next_loss=best[1][0],next_gain=mark(best[1][0]),
                                 median_gain=mark(float(np.median([a for a,k in best]))),
                                 versus_zero=mark(1.),versus_Lift=mark(stats["Lift"]))
                        for title,keys in (("application",p.APPLICATION),("benchmarks",p.BENCHMARKS)):
                            b,k=min((stats[k],k)for k in keys if k!=m)
                            rec[title]=k
                            rec[title+"_gain"]=mark(b)
                        out.append(rec)
    return out


def contrasts(root):
    out=[]
    for t in p.MILESTONES:
        d=csv_rows(root/t/"contrasts.csv")
        for q in d:
            if q["nominee"] in (p.NOMINEE,p.CHALLENGER,p.DECISION,"PatchTeacher"):
                out.append({"clock":t,**q})
    return out


def study(root,dest,label,folder,run,signature,paired=False):
    table=root/folder
    seal=root/"audit"/run/"sealed.json"
    assert stamp(seal)==signature==get(table/"decision.json")["seal"]
    for name,h in get(table/"decision.json")["panels"].items():
        p=table/(name+".npz")
        if paired or p.exists():assert stamp(p)==h,p
    write(dest/"evidence"/(label+".json"),seal.read_bytes())
    for f in [table/"decision.json",*sorted(table.glob("*.csv"))]:
        write(dest/label/f.name,f.read_bytes())


def replay(root,dest):
    for folder,label,required in [
        ("replayout53a","later",{"scores","checks","contrasts"}),
        ("tracedata53a","trace",{"scores","costs","contrasts"}),
        ("clockout53a","clock",{"durations"})]:
        path=root/folder
        info=path/"analysis.json"
        audit=get(info)
        assert audit["record"]==stamp(root/"results53a"/"record.json")
        assert audit["signature"]==H and audit["retrospective"] is True
        assert set(audit["tables"])==required
        folder_out=dest/"replay"/label
        for name,h in audit["tables"].items():
            table=path/(name+".csv")
            assert stamp(table)==h
            write(folder_out/table.name,table.read_bytes())
        write(folder_out/info.name,info.read_bytes())


def compute(root,dest,paired=False):
    replay(root,dest)
    main,aux=require(root,paired)
    table=rankings(main)
    record(dest/"ranking.csv",table)
    record(dest/"primary.csv",contrasts(main))
    record(dest/"supplement.csv",contrasts(aux))
    for t in p.MILESTONES:
        for name in ("risks","modes","legacy","pitch","selective","reliability","swap","cell","orders"):
            f=main/t/(name+".csv")
            if not f.exists():raise FileNotFoundError(f)
            write(dest/t/f.name,f.read_bytes())
        write(dest/t/"extra.csv",(aux/t/"risks.csv").read_bytes())
    for name in ("verdict.json","record.json"):
        write(dest/name,(main/name).read_bytes())
    for name in ("fits.csv","training.csv","speed.csv","costs.json","prep.csv"):
        write(dest/"costs"/name,(root/"costs"/name).read_bytes())
    for name in ("SEAL.json","SUPP.json"):
        src=root/"audit"/"score53a"/name
        assert stamp(src)==(H if name=="SEAL.json"else A)
        write(dest/"evidence"/name,src.read_bytes())
    study(root,dest,"span","spanout53a","timing53a",
          "bd3c6758d5891fccc35277ddf7e16e3060959073bf061562be1f2c4f889954e2",paired)
    study(root,dest,"joint","jointout53a","joint53a",
          "a419557c8e4ba80e9fa611af73bea9c4a321e6548baa6d66867b4063f350c12f",paired)
    study(root,dest,"cut","cutout53a","cutblind53a",
          "cd1223b1f58e6d1bd902c3b65000c66b34c80fa6b772fddfd52a8251df43518a",paired)
    study(root,dest,"witness","proofout53a","proofblind53a",
          "320756df8551256e3be0ce10d8ccf3bd39608f715dbec41614d030e7b4653afb",paired)
    study(root,dest,"fork","forkout53a","forkblind53a",
          "bd2b7f817eed338189b46f4a3d44d3841c9855fefd57c47bdb1ab1915dccebbd",paired)
    orders=root/"audit"/"forkblind53a"/"locked.json"
    assert stamp(orders)==get(dest/"evidence"/"fork.json")["locked"]=="15b990b4712020e610bad3d23aff0dee4d47a7ceaa30ab943c2c789fce176dd0"
    write(dest/"evidence"/"forkOrders.json",orders.read_bytes())
    study(root,dest,"center","centerout53a","centerblind53a",
          "93520e291e66a7f4825afa1c0f5296201d332bf14877f1e8c1e63e6c9a25a225",paired)
    study(root,dest,"scaleheld","scaleout53a","scaleblind53a",
          "93fa8c299802242a4d03c3cfee0707685543e5a73ebb77c77c627889dac40917",paired)
    for name in ("Update","Direct"):
        stats=root/"info53a"/(name+".csv")
        data=csv_rows(stats)
        assert len(data)==132 and all(z["reader"]==name for z in data)
        assert all(np.isfinite(float(z["score"])) for z in data)
        write(dest/"probes"/stats.name,stats.read_bytes())
    print("saved",dest,len(table))


if __name__=="__main__":
    compute(Path(sys.argv[1]),Path(sys.argv[2]),"--paired"in sys.argv)
