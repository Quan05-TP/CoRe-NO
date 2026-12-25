"""Scoring host. Pure NumPy, no learning or threshold optimization."""
from pathlib import Path
import json
import numpy as np
from . import plan as A, audit
from response26 import report as E, evidence as V
from continuum25 import geometry as G, reliability as C, resampling as B

P,I,H,R = A.P,A.I,A.H,A.R
HOLD = A.ARMS.index("Hold")
READERS = ("calibrated","head","source","half","full","noPhase","noBand","diagonal","combined")
SEEDS = len(P.SEEDS)
REPS = ("Periodic","Maze")
# The H25 code uses the same seed draw stream for every panel, separate
# independent draw streams for the case axes, and one count for fixed data.
STREAM = {"Periodic":"Wave-Layer","Maze":"Wave-Gauss"}
assert SEEDS==8 and E.ALL==A.ARMS and E.S.ID==0 and HOLD==120


def collapse(z,panel):
    x = z[:,A.GROUPS[panel]]
    if panel in REPS:
        return x
    if panel=="Hamburg":
        # 9 overlapping windows in the first run, 3 in the second.
        v = np.mean(x[:,:9],1)*.5+np.mean(x[:,9:],1)*.5
        return v[:,None]
    return np.mean(x,1,keepdims=True)


def boot(z,panel,draws):
    v = collapse(z,panel)
    assert v.shape[0]==SEEDS
    data = B.distribution(v.reshape(*v.shape[:2],-1),STREAM.get(panel,"Collision"),
                          np.arange(v.shape[1]),draws)
    return data.reshape(len(data),*v.shape[2:])


def direction(v):
    lo,hi = B.interval(v)
    return dict(mean=v[0],lo=lo,hi=hi,wins=int((v[1:B.START]>0).sum()),
                stable=int(lo>0 and np.all(v[1:B.START]>0)))


def packet(home,pin,archive,digest):
    doc = audit.check(R.locked(home/A.RECORD,pin))
    assert H.checksum(archive) == digest
    with np.load(archive,allow_pickle=False) as z:
        assert set(z.files)=={"commitment","local","target",*A.TRACES}
        assert str(z["commitment"])==pin and str(z["local"])==doc["local"]
        y = z["target"].astype(float)
        refs = {k:z[k] for k in A.TRACES}
    assert y.shape==(A.N,160) and np.isfinite(y).all()
    root = A.outputs(home,doc["code"])
    for k in R.NUMERIC:
        f = root/(A.MODE+"_"+k+".npz")
        assert H.checksum(f)==doc["files"][f.name]
        with np.load(f,allow_pickle=False) as z:
            assert str(z["input"])==doc["input"] and str(z["arm"])==k
            refs[k] = z["output"][A.RESTORE].astype(float)
    refs["Hold"] = np.zeros((A.N,16))
    assert set(refs)==set(R.REF) and all(v.shape==(A.N,16) and np.isfinite(v).all()
                                     for v in refs.values())
    return doc,y,refs


def probabilities(d):
    f = d["features"]
    q = [f[:,13:18],C.logistic(d["logits"][:,:5]),f[:,18:23],np.full((A.N,5),.5)]
    q.extend(f[:,j:j+5] for j in (29,34,39,44,49))
    prob = np.stack(q,-1).astype(float)
    assert prob.shape == (A.N,5,len(READERS)) and prob.min()>=0 and prob.max()<=1
    return prob


def models(home,doc,y,refs,budget):
    root = A.outputs(home,doc["code"])
    # Use the same contiguous reduction order for zero-minus-label and label.
    label = np.ascontiguousarray(y[:,I.CORE])
    err = np.full((SEEDS,A.N,len(A.ARMS)),np.nan)
    probability = np.full((SEEDS,A.N,5,len(READERS)),np.nan)
    loss = np.full((SEEDS,A.N,5),np.nan)
    cov = np.full((SEEDS,A.N,*V.W[:2]),np.nan)
    for j,k in enumerate(R.REF):
        err[:,:,HOLD+j] = G.rms(refs[k]-label)
    for i,seed in enumerate(P.SEEDS):
        for j,arm in enumerate(P.ALL):
            name = R.key(A.MODE,arm,seed,budget)
            f = root/(name+".npz")
            assert H.checksum(f)==doc["files"][f.name]
            d = audit.load(f,arm)
            raw = d["deep"].astype(float)
            adj = raw*d["factor"][:,None]
            err[i,:,2*j] = G.rms(raw[A.RESTORE]-label)
            err[i,:,2*j+1] = G.rms(adj[A.RESTORE]-label)
            if arm==P.NOMINEE:
                probability[i] = probabilities(d)[A.RESTORE]
                loss[i] = np.sqrt(G.region_power(raw[A.RESTORE]-label))
                cov[i] = V.assess(y,d["baseline"][A.RESTORE],d["law"][A.RESTORE])[...,0]
        print("evaluated",budget,i+1,flush=True)
    assert np.array_equal(loss[:,:,0],err[:,:,0])
    return err,probability,loss,np.sqrt(G.region_power(label)),cov


def field(rows,budget,err,draws):
    trials = {k:boot(err,k,draws) for k in A.GROUPS}
    for k,v in trials.items():
        for j,arm in enumerate(A.ARMS):
            rows["risk"].append(dict(clock=budget,panel=k,rival=arm,rmse=v[0,j],
                                      hold=v[0,HOLD],skill=G.points(v[0,j],v[0,HOLD])))
    E.compare(dict(clock=budget),trials,rows,rows["seeds"],A.PRIMARY,(.25,)*4,A.ARMS)
    for panel in (*A.PANELS,E.MACRO):
        rule = E.ENVELOPE if panel==E.MACRO else E.SINGLE
        for pool in ("matched","current"):
            row, = [t for t in rows["envelopes"] if t["clock"]==budget and t["panel"]==panel
                    and t["rule"]==rule and t["group"]==pool]
            rows["decision"].append(row.copy())

def recovery(rows,budget,probability,loss,hold,draws):
    brier = (probability-(loss<hold[None])[...,None])**2
    assert brier.shape==(SEEDS,A.N,5,len(READERS))
    # Accuracy event and external field are fixed for all probability heads.
    for panel,sl in A.GROUPS.items():
        dist = boot(brier,panel,draws)
        for k,name in enumerate(READERS):
            for j,region in enumerate(C.REGIONS):
                r = dist[:,j,k]
                primary = dist[:,j,0]
                rows["probability"].append(dict(clock=budget,panel=panel,region=region,
                    estimator=name,brier=r[0],calibrated=primary[0],**direction(r-primary)))
        # Avoid presenting pooled unequal-length windows as equal-weight
        # run-level AUC. Both individual Hamburg experiments are listed.
        if panel == "Hamburg":
            continue
        for k,tag in enumerate(READERS):
            series = [C.rankstats(probability[i,sl,0,k],loss[i,sl,0],hold[sl,0]) for i in range(SEEDS)]
            values = C.average([v[0] for v in series])
            assert abs(values[3]-dist[0,0,k])<1.e-12
            rows["calibration"].append(dict(clock=budget,panel=panel,estimator=tag,windows=int(values[0]),
                  event=values[1],probability=values[2],brier=values[3],ece=values[4],
                  auc=values[5],defined=int(sum(np.isfinite(v[0][5]) for v in series)),
                  ties=values[6],distinct=values[7]))
            ret = C.average([v[2] for v in series])
            for t,r in zip(C.CHECK,ret):
                rows["retained"].append(dict(clock=budget,panel=panel,estimator=tag,
                    coverage=t,event=r[0],rmse=r[1],hold=r[2],skill=r[3]))


def mechanism(rows,budget,cov,draws):
    # Native-law minus suppressed-path comparisons on identical residuals.
    for panel in A.GROUPS:
        d = boot(cov,panel,draws)
        for j,domain in enumerate(V.DOMAINS):
            for k,variant in enumerate(V.LAW[1:],1):
                rows["paths"].append(dict(clock=budget,panel=panel,domain=domain,
                       variant=variant,full=d[0,0,j],other=d[0,k,j],**direction(d[:,k,j]-d[:,0,j])))


TABLES = ("risk","comparisons","seeds","envelopes","decision","paths","probability",
          "calibration","retained")
FILES = tuple(k+".csv" for k in TABLES)


def evaluate(pairs,folder,code,pin,digest,draws=B.DRAWS):
    rows = {k:[] for k in TABLES}
    clocks = []
    previous = None
    for budget,(err,probability,loss,hold,cov) in pairs:
        clocks.append(budget)
        assert all(np.isfinite(q).all() for q in (err,probability,loss,hold,cov))
        assert np.min(err)>=0 and np.array_equal(loss[:,:,0],err[:,:,0])
        assert np.array_equal(err[:,:,HOLD],np.broadcast_to(hold[:,0],err.shape[:2]))
        assert np.array_equal(err[:,:,HOLD:],np.broadcast_to(err[0:1,:,HOLD:],err[:,:,HOLD:].shape))
        if previous is not None:
            assert np.array_equal(previous,err[:,:,HOLD:])
        previous = err[:,:,HOLD:].copy()
        field(rows,budget,err,draws)
        recovery(rows,budget,probability,loss,hold,draws)
        mechanism(rows,budget,cov,draws)
        print("draws",budget,draws,flush=True)
    assert tuple(clocks)==P.CLOCKS
    assert len(rows["decision"])==24 and len(rows["seeds"])==2*8*len(A.ARMS)
    for k in TABLES:
        G.table(folder/(k+".csv"),rows[k])
    winners = {}
    for pool in ("matched","current"):
        focus = [r["stable"] for r in rows["decision"] if r["group"]==pool and r["panel"]!="Maze"]
        assert len(focus)==10
        winners[pool] = int(all(focus))
    record = dict(code=code,pin=pin,packet=digest,draws=draws,
                  files={k:H.checksum(folder/k) for k in FILES},
                  counts={k:len(rows[k]) for k in TABLES},sweep=winners)
    receipt = H.receipt(folder/"manifest.json",record)
    print("results",record["counts"],receipt,flush=True)
    return receipt


def run(home,pin,archive,digest,output):
    doc,y,refs = packet(home,pin,archive,digest)
    folder = home/"evaluation27"/pin
    pairs = ((b,models(home,doc,y,refs,b)) for b in P.CLOCKS)
    receipt = evaluate(pairs,folder,doc["code"],pin,digest)
    G.archive(folder,[*FILES,"manifest.json"],output)
    return receipt,H.checksum(output)
