"""Secondary analyses for an audited result archive. Never changes the frozen report."""
from pathlib import Path
import argparse
import contextlib
import csv
import io
import numpy as np
import audit_result423 as audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file", type=Path)
    ap.add_argument("--sha256", required=True)
    opt = ap.parse_args()
    sha, d, payload = audit.archive(opt.file, opt.sha256)
    ids = audit.protocol(d, payload)
    pool = audit.collect(d, payload, ids)
    with contextlib.redirect_stdout(io.StringIO()):
        audit.summarize(pool, d["summary"], False)
    out = opt.file.parent
    rows, tab, cases = [], [], {}
    avg = {}
    for k, by_method in pool.items():
        t, v = k.split("/")
        loss = {m: np.mean([s[i][1] for i in audit.SEEDS], axis=0) for m,s in by_method.items()}
        cases[k] = loss
        avg[k] = e = {m: np.sqrt(x.mean()) for m,x in loss.items()}
        val = {m: np.mean([s[i][0] for i in audit.SEEDS]) for m,s in by_method.items()}
        rank = sorted(e, key=e.get)
        r = d["summary"]["contrasts"][k]
        ref = r["reference"]
        ctx = [m for m in val if m in ("DK","NP","B","ICON") and k != "XC/0"]
        cf = min(ctx,key=lambda m:(val[m],m)) if ctx else None
        def pct(m):
            return 100*(1-e["P"]/e[m]) if m else None
        core = t in ("AR","AA","AG","AR0")
        for i,m in enumerate(rank):
            runs = [f"{t}-{m}-{seed}" for seed in audit.SEEDS]
            u = [d["score_receipts"][n]["views"][v] for n in runs]
            models = [d["freeze"]["models"][n] for n in runs]
            coverage = np.mean([item["raw_normal_90_coverage"] for item in u]) if "raw_normal_90_coverage" in u[0] else None
            rows.append([t,v,m,i+1,m==ref,val[m],e[m],len(loss[m]),
                         "physical" if t=="XC" else "core NRMSE" if core else "NRMSE",
                         coverage,models[0].get("parameters"),sum(f["seconds"] for f in models)])
        tab.append([t,v,ref,e['P'],e[ref],r['reduction_pct'],*r['bootstrap95_pct'],
                    cf,pct(cf),pct('S') if 'S' in e else None,pct('I') if 'I' in e else None,
                    rank.index('P')+1,len(rank),rank[0],e[rank[0]]])
    def write(name, header, values):
        with (out/name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split())
            w.writerows(values)
    write("contrasts423.csv", "task view reference P_error ref_error reduction_pct low95 high95 context_ref vs_context_pct vs_S_pct vs_I_pct P_rank methods descriptive_best best_error",tab)
    write("methods423.csv", "task view method test_rank official_ref validation_mean pooled_error groups metric raw_90_coverage_full params fit_seconds_across_3_seeds",rows)
    assert len(rows)==353 and len(tab)==56
    primary = audit.PRIMARY
    ref = {t+'/'+v:r for t,v,r,*_ in tab}
    context = {x[0]+'/'+x[1]:x[8] for x in tab}
    rng = np.random.default_rng(103)
    def contrast(title,keys,choice):
        ratios, draws = [], []
        for k in keys:
            x,y = cases[k]['P'], cases[k][choice[k]]
            ratios.append(np.sqrt(x.mean()/y.mean()))
            sample = []
            for _ in range(100):
                idx = rng.integers(len(x),size=(100,len(x)))
                sample.extend(np.sqrt(x[idx].mean(1)/y[idx].mean(1)))
            draws.append(sample)
        point = 100*(1-np.prod(ratios)**(1/len(keys)))
        boot = 100*(1-np.prod(draws,axis=0)**(1/len(keys)))
        lo,hi = np.quantile(boot,[.025,.975])
        print(title, [choice[k] for k in keys], '%.3f [%.3f, %.3f]'%(point,lo,hi))
    print("Exploratory fixed-model paired intervals, 10000 draws. Positive favors P. No multiplicity adjustment.")
    contrast("Source context",primary,context)
    for m in ("S","I"):
        contrast(m,primary,{k:m for k in primary})
    contrast("Without LDC",primary[1:],ref)
    keys = [t+'/test' for t in audit.STRICT]
    print("All seven strict tasks, descriptive only, airfoil cases may overlap",
          round(100*(1-np.prod([avg[k]['P']/avg[k][ref[k]] for k in keys])**(1/len(keys))),3))
    for k in primary:
        print(k, "validation winner",ref[k], "diagnostic rank", sorted(avg[k],key=avg[k].get).index(ref[k])+1, "of",len(avg[k]))
    print("Reduction (%) with taps compared with the same fit when taps are removed, then with a separate no-tap fit for AR.")
    for t in ("AR","AA","AG"):
        for m in ("P","I","S"):
            e = avg[t+"/test"][m]
            print(t,m,round(100*(1-e/avg[t+"/view_NoTaps"][m]),3))
    print("AR P vs AR0 P",round(100*(1-avg["AR/test"]["P"]/avg["AR0/test"]["P"]),3))
    print("ZIP",sha)


if __name__ == "__main__":
    main()
