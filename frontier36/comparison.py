"""Local prespecified summary of the sealed, per-cluster error table."""
from collections import defaultdict
from pathlib import Path
import csv,io,json,time
import numpy as np
from . import protocol as A,measure as M,resample as B,evaluate as Q,receipt as R,layout as L

FIRST=B.FIRST
ID={k:i for i,k in enumerate(A.METHODS)}
MAIN=ID[A.NOMINEE]
RAW=ID[A.NATIVE]
DIRECT=tuple(x+".Native"for x in ("Chart","ChartDirect","Flight","FlightReverse","FlightLoose","FlightStatic"))
DIAGNOSTIC=("Chart.Full","Chart.Margin","Chart.Hard","Chart.Verify","Free.Margin","Flight.Native","Chart.Native")
POOLS=("matched","practical","current","all")
MACROS=A.COMPOUNDS
CHECK=set(A.groups())|set(MACROS)
EXTRA=("Nek","CBL","Mesh")
CORE=("Smoke","Tracer","Buoyancy","transfer")
BROAD=CORE+("Wave-Layer","Wave-Gauss","Room")
FOCUS=list(dict.fromkeys((A.NOMINEE,)+A.SECONDARY+DIRECT+
      ("March.Native","March.Margin","FullAKR.Native","FullAKR.Margin","Trace","TraceJ0","Hold")))
CONTRASTS={k:tuple(k.split(".")[0]+"."+x for x in
              (A.AUDIT+A.PHASE if k.startswith("Flight")else A.AUDIT))for k in DIRECT}
CONTRASTS["Chart.Full"]=A.names("Chart",A.DETAIL)+("Free.Full","Chart.Native","March.Full")
CONTRASTS[A.NOMINEE]=tuple(k for k in FOCUS if k!=A.NOMINEE)
CONTRASTS["Flight.Native"]+=("FlightReverse.Native","FlightLoose.Native","FlightStatic.Native","Chart.Native")
CONTRASTS["Chart.Native"]+=("ChartDirect.Native","ChartPure.Native","ChartZero.Native","ChartBackward.Native",
               "ChartLoose.Native","ChartNoFlow.Native","ChartNoLag.Native","March.Native")
assert all(k in ID for key,val in CONTRASTS.items()for k in (key,)+val)


def add(rows,label,row):
    if label in rows:assert list(rows[label][0])==list(row),label
    rows.setdefault(label,[]).append(row)


def stats(v):
    h=B.point(v)
    return dict(gain=h["gain"],lo=h["lo"],hi=h["hi"],positive=int(h["wins"]),
                minSeed=h["worst"],maxSeed=h["best"],pass95=int(h["stable"]))


def envelope(rows,meta,r,rule,leaders,risks):
    for group in A.POOLS:
        target=risks[group]
        for key in (A.NOMINEE,A.NATIVE):
            if key==A.NATIVE and group!="bare":continue
            x=r[:,ID[key]]
            g=B.gain(x,target)
            add(rows,"envelopes",dict(**meta,primary=key,pool=group,rule=rule,
                     winner=leaders[group],risk=x[0],ref=target[0],skill=100.*(1.-x[0]),
                     rivalSkill=100.*(1.-target[0]),**stats(g)))
            if group in POOLS+("bare","hold","neural","trace"):
                for i,seed in enumerate(A.SEEDS,1):
                    add(rows,"seed_envelopes",dict(**meta,primary=key,pool=group,rule=rule,
                         seed=seed,risk=x[i],ref=target[i],gain=g[i]))
    return risks,leaders


def comparisons(rows,meta,r,raw=None):
    # Bootstrap all 762 paired contrasts in bounded slices.
    for j in range(0,len(ID),48):
        y=r[:,j:j+48]
        gain=B.gain(r[:,MAIN:MAIN+1],y)
        h=B.point(gain)
        for t,k in enumerate(A.METHODS[j:j+48]):
            val=y[0,t]
            name=j+t
            add(rows,"paired",dict(**meta,method=k,
                rmse=raw[name]if raw is not None else np.nan,
                hold=raw[B.HOLD]if raw is not None else np.nan,
                risk=val,skill=100.*(1.-val),delta=100.*(val-r[0,MAIN]),
                **{a:int(v[t])if a in ("stable","wins")else v[t]for a,v in h.items()}))
    for key,alternatives in CONTRASTS.items():
        for k in alternatives:
            x,y=r[:,ID[key]],r[:,ID[k]]
            add(rows,"contrasts",dict(**meta,primary=key,other=k,skill=100.*(1.-x[0]),
                        reference=100.*(1.-y[0]),delta=100.*(y[0]-x[0]),**stats(B.gain(x,y))))
    for k in A.METHODS:
        add(rows,"seed_risk",dict(**meta,method=k,
                                  **{str(seed):r[i,ID[k]]for i,seed in enumerate(A.SEEDS,1)}))
    ref,leaders=B.minima(r)
    return envelope(rows,meta,r,"common",leaders,ref)


def single(rows,budget,layout,blocks):
    for k,ix in layout.extra.items():
        raw=B.raw(B.panel_cube(blocks,layout,budget,k))
        r=B.normalize(raw)
        v,leader=B.minima(r)
        for j in A.METHODS:
            add(rows,"strata",dict(clock=budget,panel=k.split("/")[0],scope=k.split("/")[1],
                                 n=len(ix),method=j,rmse=raw[0,ID[j]],hold=raw[0,B.HOLD],
                                 skill=100.*(1.-r[0,ID[j]])))
        for group in POOLS:
            g=B.gain(r[:,MAIN],v[group])
            add(rows,"strata_pool",dict(clock=budget,panel=k.split("/")[0],scope=k.split("/")[1],
                    n=len(ix),pool=group,winner=leader[group],skill=100.*(1.-r[0,MAIN]),
                    rivalSkill=100.*(1.-v[group][0]),gain=g[0],positive=int((g[1:]>0.).sum())))


def compare_clock(rows,budget,blocks,layout):
    start=time.perf_counter()
    seed,groups=B.plan()
    aggregates={}
    best={}
    leaders={}
    raw0={}
    influence={}
    for k in A.PANELS:
        x=B.panel_cube(blocks,layout,budget,k)
        z=B.raw(x,(seed,groups[k])if k in groups else None)
        raw0[k]=z[0].copy()
        r=B.normalize(z)
        del z
        meta=dict(clock=budget,panel=k)
        v,l=comparisons(rows,meta,r,raw0[k])
        if k in groups:
            best[k]=v
            leaders[k]=l
            influence[k]=B.omit(x)
            for name,weights in MACROS.items():
                if k not in weights:continue
                if name not in aggregates:aggregates[name]=weights[k]*r
                else:aggregates[name]+=weights[k]*r
        print("paired",budget,k,round(time.perf_counter()-start,2),flush=True)
        del r,x
    for k,w in MACROS.items():
        meta=dict(clock=budget,panel=k)
        r=aggregates.pop(k)
        comparisons(rows,meta,r)
        v={g:sum(a*best[m][g]for m,a in w.items())for g in A.POOLS}
        names={g:"|".join(m+"="+leaders[m][g]for m in w)for g in A.POOLS}
        envelope(rows,meta,r,"perPanel",names,v)
        del r
    single(rows,budget,layout,blocks)
    leave(rows,budget,layout,raw0,influence)


def leave(rows,budget,layout,raw0,omit):
    # For TIDE, repeat the two configurations with a single start dropped
    # separately, then jointly with the shared starts dropped in pairs.
    # Unmatched clusters have separate IDs in the last joint block.
    def record(name,excluded,groups,data):
        r=B.aggregate(data,groups)
        common=B.minima(r[None])[0]
        for pool in POOLS:
            ix=[ID[j]for j in A.POOLS[pool]]
            panel=sum(w*data[m][ix].min()for m,w in groups.items())
            add(rows,"leave",dict(clock=budget,panel=name,omitted=excluded,pool=pool,
                skill=100.*(1.-r[MAIN]),common=B.gain(r[MAIN],common[pool][0]),
                perPanel=B.gain(r[MAIN],panel)))
    base={k:B.normalize(raw0[k][None])[0]for k in A.groups()}
    for k in A.groups():
        for i,q in enumerate(layout.names[k]):
            u=dict(base)
            u[k]=omit[k][i]
            tag=k+"_"+q
            record(k,tag,{k:1.},u)
            for name,w in MACROS.items():
                if k in w:record(name,tag,w,u)
    for i,q in enumerate(L.SHARED+("TIDE8_and_TIDE6",)):
        u=dict(base)
        for k in ("Tracer","Buoyancy"):u[k]=omit[k][i]
        for name,w in MACROS.items():
            if "Tracer"in w:record(name,"joint_"+q,w,u)


def decide(rows):
    def filter_row(r):
        return r["primary"]==A.NOMINEE and (r["panel"]not in MACROS or r["rule"]=="perPanel")
    d={(v["clock"],v["panel"],v["pool"]):v for v in rows["envelopes"]if filter_row(v)}
    for b in A.CLOCKS:
        for group in POOLS:
            for k in A.PANELS+tuple(MACROS):
                v=d[b,k,group]
                add(rows,"decision",dict(clock=b,panel=k,pool=group,
                    role="primary"if k in CORE else "broad"if k in BROAD else "descriptive"if k in EXTRA else "auxiliary",
                    gain=v["gain"],winner=v["winner"],lower=v["lo"],upper=v["hi"],
                    positive=v["positive"],pass95=v["pass95"]if k in CHECK else ""))
    labels=[("practicalMatched",POOLS[:2]),("includingCurrent",POOLS[:3]),("includingAll",POOLS)]
    flags={}
    for scope,pools in labels:
        def passes(sets):
            return all(d[b,k,g]["pass95"]for b in A.CLOCKS for k in sets for g in pools)
        strong=passes(BROAD) and all(d[b,k,g]["gain"]>0. for b in A.CLOCKS for k in EXTRA for g in pools)
        flags[scope]=dict(transfer=bool(passes(CORE)),broad=bool(strong))
    return flags


def build(blocks,layout):
    rows={}
    for budget in A.CLOCKS:compare_clock(rows,budget,blocks,layout)
    return rows,decide(rows)
