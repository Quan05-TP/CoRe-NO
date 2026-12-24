"""Optional additional numerical control with the same receiver budget.

Never change the primary physics cache. Refit from the same trace for
every participant, charging the full process time of this supplemental
search. Neither test cohort labels nor other measurements are read.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from . import front as F, split as S, dispersion as D
from . import chart as C
B = F.B


def need(branch,score,old):
    # Local failure and evidence of proximity to the damped chart.
    # The score is only an allocation rule, never proof of a good fit.
    diff = score[:,3]-score[:,:2].max(1)
    return (old[:,0]>1.e-7)&((branch==1)|(diff>=-.5)|(old[:,0]<.012))


def update(x,mode,r):
    i = np.flatnonzero(r["branch"]!=2)
    if not len(i):
        return dict(index=i,accept=np.zeros(len(x),bool))
    score = r["scores"][i]
    branch = r["branch"][i]
    row = r["res_best"].copy()
    extra = np.flatnonzero(need(branch,score,row))
    count = np.zeros(len(i),int)
    trace = x[i].astype(float)
    for j in extra:
        # Allow additional effort only for credible but unresolved fits.
        q,p = S.try_all(trace[j],mode,row[j],maxpasses=1)
        vals = [len(p)]
        if q[0]>1.e-7 and (branch[j]==1 or score[j,3]-np.max(score[j,:2])>2. or q[0]<.03):
            u,o = S.recover(trace[j],mode,q)
            vals.append(len(o)-1)
            q = u
            if q[0]>1.e-7:
                q,o = S.M.rerun(trace[j],mode,q,levels=30,limit=6,starts=56)
                vals.append(len(o)-1)
        count[j] = sum(vals)
        if q[0]>row[j,0]:
            raise ArithmeticError("worse fit replaced")
        row[j] = q
    good = row[:,0]<1.e-7
    accepted = np.zeros(len(x),bool)
    accepted[i[good]] = True
    z = dict(index=i,accept=accepted,trial=row,attempt=count)
    if good.any():
        y,h = D.results(trace[good],mode,row[good])
        p = C.path(row[good])
        z.update({"action_"+k:v for k,v in y.items()})
        z.update({"detail_"+k:v for k,v in h.items()})
        z["path"] = p
    if not all(np.isfinite(v).all()for v in z.values()):
        raise FloatingPointError("packet")
    return z


def read(p,q,f):
    with np.load(p,allow_pickle=False)as a:
        if str(a["physics"])!=F.sha(f) or str(a["input"])!=F.P.digest(q):
            raise ValueError(p)
        z = {k:a[k]for k in a.files if a[k].ndim>0}
        if z["accept"].shape!=(len(q),):
            raise ValueError("alignment")
        return z,float(a["cpu"])


def precompute(root,mode,pin):
    base = root/"physics"/mode
    out = root/"expanded"/mode
    out.mkdir(parents=True,exist_ok=True)
    if F.sha(base/"manifest.json")!=pin:
        raise ValueError("physics manifest")
    ledger = json.loads((base/"manifest.json").read_bytes())
    rows = []
    start = time.perf_counter()
    for j,(s,q,r,cost,f) in enumerate(F.batches(root,mode,ledger["input"])):
        if ledger["ledger"][j]!=[f.name,F.sha(f),cost]:
            raise ValueError("physics mismatch")
        target = out/f.name
        if not target.is_file():
            t = time.process_time()
            z = update(q,mode,r)
            bill = time.process_time()-t
            part = target.with_suffix(".part.npz")
            np.savez(part,**z,input=F.P.digest(q),physics=F.sha(f),cpu=bill)
            part.replace(target)
        case,bill = read(target,q,f)
        rows.append([target.name,F.sha(target),bill])
        print("expanded",mode,s+len(q),round(bill,2),round(time.perf_counter()-start,1),flush=True)
    if len(rows)!=len(ledger["ledger"]):
        raise ValueError("coverage")
    g = out/"manifest.json"
    doc = dict(source=pin,ledger=rows)
    if g.is_file() and json.loads(g.read_bytes())!=doc:
        raise ValueError("receipt")
    g.write_bytes((json.dumps(doc,sort_keys=True,indent=2)+"\n").encode())
    print("manifest",mode,F.sha(g),round(sum(v[2]for v in rows),2),flush=True)


if __name__=="__main__":
    precompute(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
