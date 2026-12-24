"""Retrospective comparisons on the spent wave archive and historical starts."""
from pathlib import Path
import csv
import json
import sys
import time
import numpy as np

from . import groups as G, legacy as L, excitation as E, historical as D, sets as S
from . import hypotheses as H

B = G.B


def run_excitation(work,output,mode):
    x,_ = L.history(work)
    start = time.perf_counter()
    y,other = E.project(x[:,B.geometry(mode)[1]],mode,steps=11,rule="profile",fit_drag=True)
    q = dict(**y)
    for k,j in enumerate(other):
        q.update({a+str(k+2):v for a,v in j.items()})
    np.savez(output/("historical_"+mode+".npz"),**q)
    print(mode,round(time.perf_counter()-start,3))


def wrong(work,output,mode):
    x,_ = L.history(work)
    h = G.history(work/"h20",mode)
    rows = np.concatenate([h[k] for k in ("Wave-Layer","Wave-Gauss","heating")])
    ids = np.arange(0,len(x),10)
    for edge in (0,1,2):
        u = rows[:0] if edge==1 else rows
        z = np.vstack([x[ids][:,B.geometry(mode)[1]],u[:,:75]])
        y,_ = E.project(z,mode,b=edge,steps=11,rule="profile")
        np.savez(output/("stress_"+mode+str(edge)+".npz"),**y)


def solve(work,output,mode,resolution=40):
    h = G.history(work/"h20",mode)
    x = np.concatenate([h[k]for k in B.HISTORY[:2]])[:,:75].astype(float)
    bank = {k:B.select(S.new(output/"training",k),mode)for k in ("stripes","lens")}
    pr = H.prior(x,bank)
    out = []
    for i in range(0,len(x),32):
        out.append(H.candidates(x[i:i+32],mode,pr[i:i+32],budget=6,n=resolution))
    rec = {k:np.concatenate([o[k]for o in out])for k in out[0]}
    prefix = "hypothesis_" if resolution==40 else "coarse_"
    np.savez(output/(prefix+mode+".npz"),**rec)
    if resolution==20:
        for limit in (1,3,6):
            f = H.retrieve(rec,cap=limit)[0]
            print(mode,limit,[B.status(h[k][:,75:],u)["gain"]for k,u in zip(B.HISTORY,np.split(f,2))])


def export(work,output):
    rows = []
    _,d = L.history(work)
    target = d[:,-1,3:7,3:7].reshape(len(d),16).astype(float)
    f = work/"h21"/"Damped"/"cohort.json"
    meta = json.loads(f.read_bytes())
    truth = np.array([meta["groups"][r["cluster"]] for r in meta["entries"]])
    for mode in B.MODES:
        def row(name,arm,y,a,recover):
            q = D.evaluate(y.astype(float),a.astype(float),recover)
            if q["hit"] in (0.,1.):
                q["AUC"] = None
            rows.append(dict(layout=mode,source=name,arm=arm,n=len(y),**q))
        h = G.history(work/"h20",mode)
        with np.load(output/("historical_"+mode+".npz"),allow_pickle=False) as z:
            p = np.where((z["atoms"]==2)[:,None],z["params2"][:,-2:],z["params3"][:,-2:])
            e = np.linalg.norm(target-z["vector"],axis=1)/np.linalg.norm(target,axis=1)
            print(mode,(abs(p-truth)<.01).all(1).sum(),(z["mismatch"]<1.e-6).sum(),
                  (e<.001).sum(),round(np.median(e),7),round(np.max(e[z["mismatch"]<1.e-6]),4))
            row("Damped","profile",target,z["regression"],z["risk"])
            row("Damped","joint",target,z["vector"],-z["mismatch"])
            for value in (.001,.03,.10):
                u = 1./(1.+z["mismatch"]/value)
                v = u[:,None]*z["vector"]+(1.-u[:,None])*z["regression"]
                r = (1.-u)*z["risk"] + u/(1.+10.*z["mismatch"])
                row("Damped","blend"+str(value),target,v,r)
        for b in (0,1,2):
            names = ["Damped120"] if b==1 else ["Damped120",*B.HISTORY[:2],"heating"]
            pos = 0
            with np.load(output/("stress_"+mode+str(b)+".npz"),allow_pickle=False) as z:
                for key in names:
                    y = target[::10] if key=="Damped120" else h[key][:,75:]
                    s = slice(pos,pos+len(y))
                    pos += len(y)
                    v,r = z["vector"][s],z["mismatch"][s]
                    print(mode,b,key,"accepted",int((r<.003).sum()),len(y))
                    row(key,"edge"+str(b),y,v,-r)
                    row(key,"soft"+str(b),y,v/(1.+r[:,None]/.003),-r)
        with np.load(output/("hypothesis_"+mode+".npz"),allow_pickle=False) as z:
            for i,k in enumerate(B.HISTORY[:2]):
                w = slice(i*128,i*128+128)
                y = h[k][:,75:]
                a,r,f,l = H.retrieve(z)
                row(k,"mixture",y,l[w],r[w])
                row(k,"inverse",y,f[w],r[w])
                for count in (1,3,6):
                    a,r,_,_ = H.retrieve(z,cap=count)
                    row(k,"combined"+str(count),y,a[w],r[w])
    return rows


if __name__=="__main__":
    job = sys.argv[1]
    paths = tuple(map(Path,sys.argv[2:4]))
    if job=="export":
        rows = export(*paths)
        with Path(sys.argv[4]).open("x",newline="",encoding="utf8")as f:
            a = csv.DictWriter(f,fieldnames=rows[0])
            a.writeheader()
            a.writerows(rows)
    else:
        {"inverse":solve,"coarse":lambda *args:solve(*args,resolution=20),"joint":run_excitation,"stress":wrong}[job](*paths,sys.argv[4])
