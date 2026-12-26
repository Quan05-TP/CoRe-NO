"""Convert each stored line of the later development runs without filtering."""
import ast,csv,re
import numpy as np
from pathlib import Path

NAMES=("OrderDense","Choice","Position","Repeat","Bridge","Cone","Window")
PILOT=("Junction","Balanced","Implicit","Coupled")
ROUTE=("Paths","PathsTime","PathsWide","NoContinuation","NoClosure")
ISOLATED=("Paths","Balanced","Bridge","Position","Repeat","Window","PathsTime")
SPLIT=("Position","Repeat","Bridge","Balanced","Window")
EARLY=("Choice","Position","Repeat","Bridge")
SEEDS=(43537,43541,43543)


def table(src,path,batches):
    rows=[]
    pins={}
    for log in batches:
        lines=(src/(log+".log")).read_text().splitlines()
        for line in lines:
            if line.startswith("bank "):
                seed,n,cap,eta=line.split()[-4:]
            if line.startswith("Model "):
                _,name,size,pin,s=line.split(" ",4)
                assert s.startswith("{")
                used=ast.literal_eval(s)
                assert pins.setdefault((seed,n),pin)==pin
            if not line.startswith("Dev "):continue
            _,key,clock,rule,*stats=line.split()
            assert key==name
            arm,seconds=used[clock]
            assert int(n)==8192 and float(cap)==48. and float(eta)==.00054
            assert np.isfinite(np.array(stats,float)).all()and len(stats)in (17,33)
            rows.append([log,seed,name,clock,rule,size,pin,arm,"%.5f"%seconds]+stats+[""]*(33-len(stats)))
    families=["Heat","Wave","Transport","Delayed"]
    stats=families+["d"+str(i)for i in range(13)]
    names=[f+str(i)for f in families for i in range(4)]
    out=[["run","seed","model","clock","rule","parameters","draw_prefix","steps","seconds",*stats,*names]]+rows
    assert all(len(v)==len(out[0])for v in out)
    import io
    s=io.StringIO()
    csv.writer(s,lineterminator="\n").writerows(out)
    data=s.getvalue().encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    return rows


def results(src,destination):
    r=table(src,destination,["moreBanks43","policyJ43","policyK43","policyP43","isolate43"])
    for c in ("fixed","time"):
        for k in ISOLATED:
            for m in (("Learned","Static","Cap")if k in ("Paths","Balanced")else ("Only",)):
                block=[t for t in r if t[0]=="isolate43"and t[2:5]==[k,c,m]]
                assert sorted(int(t[1])for t in block)==list(SEEDS)
                p=np.mean([np.asarray(t[9:13],float)for t in block],0)
                print(c,k,m,*p.round(5),round(p.mean(),6))


def runs(base,log):
    # Run one process at a time and preserve its complete stdout.
    from . import screen as S
    names={"moreBanks43":NAMES,"policyJ43":PILOT,"policyK43":SPLIT,
           "policyP43":ROUTE,"isolate43":ISOLATED}
    seeds={"policyK43":SEEDS[1:],"isolate43":SEEDS[::-1]}.get(log,SEEDS[:1])
    for seed in seeds:S.run(base,names[log],seed=seed)
