"""Post hoc concentration and timing checks. Run on the compute host only.

Use the primary paired bootstrap, with all panels drawn before withholding
any of their weights. Retain the remaining relative weights. This is not
the design's success criterion. No action is refit on a test scenario.
"""
import csv
import sys
from pathlib import Path
import numpy as np

from .gradient_study import DESIGN, POLICIES, PANELS, CONTRAST, UNITS, PRNG
from . import horizon_stats as hs
from .archive import stamp, get, put


def summarize(t, panel, methods, vals):
    keep = np.delete(np.arange(len(PANELS)), [PANELS.index(panel)] if panel != "None" else [])
    weight = CONTRAST["Macro"][keep]
    weight /= weight.sum()
    def combine(mat):
        return np.einsum("p,ps->s", weight, mat[keep])
    main = combine(vals[:, :, 0])
    for k, ref in (("Zero", ["Zero"]), ("Trace", ["Trace"]), ("AKR", ["AKR"]),
                   ("NoReject", ["NoReject"]), ("PriorAndAnalytic", methods[8:]),
                   ("Envelope", methods[1:])):
        indices = [methods.index(i) for i in ref]
        other = combine(vals[:, :, indices].min(2))
        gain = 100*(1-main/other)
        low, high = np.quantile(gain[9:], [.025, .975])
        yield dict(clock=t, omitted=panel, reference=k, error=main[0], control=other[0],
                   gain=gain[0], low=low, high=high, wins=int((gain[1:9]>0).sum()))


def run(root, sha):
    hs.configure()
    folder = root/"brief59a"
    assert stamp(folder/"decision.json") == sha
    doc = get(folder/"decision.json")
    plan = hs.design(hs.DRAWS, PRNG, count=8, sizes=dict(zip(PANELS, UNITS)))
    methods = DESIGN.readers
    table = []
    timings = []
    for k, t in enumerate(("time", "fixed")):
        a = root/"risk59a"/str(4*k)
        assert stamp(a/"ledger.json") == doc["tests_used"][4*k]
        risk = get(a/"ledger.json")
        assert stamp(a/"comparisons.csv") == risk["comparisons"]
        with (a/"comparisons.csv").open(newline="") as stream:
            expected = {r["reference"]:r for r in csv.DictReader(stream) if r["panel"]=="Macro" and r["view"]=="adaptive"}
        rows = []
        for p in PANELS:
            x, proof = hs.load(root/"reduce59a", p, t, doc["seal"], POLICIES)
            assert proof == risk["slots"][p]
            rows.append(hs.risk(plan, p, hs.collapse(x,x["unit"],"adaptive"), [2], "cuda", policies=POLICIES)[:,:,0])
            del x
        vals = np.stack(rows)
        for panel in ("None",)+PANELS:
            for r in summarize(t, panel, methods, vals):
                if panel == "None":
                    e = expected[r["reference"]]
                    np.testing.assert_allclose([float(e[u]) for u in ("gain_pc", "lo_pc", "hi_pc")],
                                               [r[u] for u in ("gain", "low", "high")], atol=2.e-10,rtol=2.e-10)
                table.append(r)
        for name in DESIGN.models:
            times=[]
            for i in range(8):
                z = get(root/"fore59a"/t/str(i)/(name+".json"))
                assert z["order"]==doc["lock"] and z["name"]==name and z["clock"]==t and z["slot"]==i
                times.append(z["seconds"])
            timings.append(dict(clock=t, method=name, median=np.median(times), minimum=min(times), maximum=max(times)))
    out = root/"influence59a"
    out.mkdir(exist_ok=True)
    assert len(table)==96 and len(timings)==120
    for name, data in (("sensitivity",table), ("pipeline",timings)):
        hs.rows(out/(name+".csv"),data)
    info=dict(decision=sha, sensitivity=stamp(out/"sensitivity.csv"), pipeline=stamp(out/"pipeline.csv"))
    put(out/"proof.json",info)
    print(stamp(out/"proof.json"),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2])
