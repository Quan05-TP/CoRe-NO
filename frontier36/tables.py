"""Render H36, H38, H41 or H42 score cards from verified result tables only.

python -m frontier36.tables frontier36
python -m frontier36.tables pulse38
python -m frontier36.tables span41
python -m frontier36.tables trial42

The code cannot read the held-out values, train, change an estimator or
choose a replacement. The CSVs and predeclared code determine every row.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import math
import sys

NAN = float("nan")
VERBOSE = ("envelopes", "paired", "leave", "calibration", "decision",
           "depth", "projection", "contrasts", "strata_pool", "seed_envelopes")
EXTRA = ("stages", "training")


def inputs(root, toy=False):
    receipt = json.loads((root / "return.json").read_bytes())
    pins = receipt["pins"]
    assert bool(receipt["header"].get("synthetic")) == toy
    tables = {}
    wanted = VERBOSE + (() if toy else EXTRA)
    assert set(wanted) <= set(pins)
    for name, stamp in pins.items():
        path = root / "report" / (name + ".csv")
        data = path.read_bytes()
        assert sha256(data).hexdigest() == stamp["digest"], name
        if name in wanted + ("external", "rule"):
            tables[name] = list(csv.DictReader(io.StringIO(data.decode())))
            assert len(tables[name]) == stamp["length"]
    return receipt, tables


def val(r, k):
    return float(r[k] or "nan")


def fmt(x, n=2):
    if not math.isfinite(x):
        return "NA"
    return f"{x:.{n}f}"


def signed(r, k="gain", n=2):
    return fmt(val(r, k), n)


def count(r):
    return int(val(r, "n"))


def weighted(rows, key):
    use = [r for r in rows if count(r) > 0]
    return (sum(count(r) * val(r, key) for r in use) / sum(map(count, use))
            if use else NAN)


def percent(rows, k):
    return fmt(100 * weighted(rows, k), 1)


def skill(rows, k="error", h="hold"):
    den = weighted(rows, h)
    return fmt(100 * (1 - weighted(rows, k) / den)) if den > 0 else "NA"


def band(row):
    if not math.isfinite(val(row, "lo")):
        return signed(row)
    return f"{signed(row)} [{signed(row, 'lo')}, {signed(row, 'hi')}]"


def range_text(v):
    if not v or not all(math.isfinite(x) for x in v):
        return "NA"
    return f"{fmt(min(v))} to {fmt(max(v))}"


def index(table, *fields):
    m = {tuple(r[f] for f in fields): r for r in table}
    assert len(m) == len(table)
    return m


def agreement(a, b):
    if math.isnan(a) and math.isnan(b):
        return
    assert math.isclose(a, b, rel_tol=1.e-9, abs_tol=2.e-10), (a, b)


def card(root, n, *, toy=False):
    if n == 36:
        from frontier36 import protocol as A, comparison as D
    elif n == 38:
        from pulse38 import protocol as A, comparison as D
    elif n == 41:
        from span41 import protocol as A, comparison as D
    elif n == 42:
        from trial42 import experiment as A, comparison as D, evaluate as Q
    else:
        raise ValueError(n)
    receipt, t = inputs(root, toy)
    if not toy:
        if n != 42: Q = D.Q
        assert receipt["header"]["code"] == Q.CODE
        assert receipt["header"]["mask"] == Q.MASK
        ref = json.loads((root / "commitment" / "archive.json").read_bytes())
        assert receipt["header"]["commitment"] == ref["pin"]
    method = A.NOMINEE
    base = A.NATIVE.split(".")[0]
    free = A.POOLS["neural"][0]
    levels = A.PANELS + tuple(A.COMPOUNDS)
    clocks = ("time", "fixed")
    order = tuple(k for k in levels if k in D.CORE) + tuple(k for k in levels if k not in D.CORE)
    assert set(clocks) == set(A.CLOCKS)
    p = index(t["paired"], "clock", "panel", "method")
    tab = index(t["envelopes"], "clock", "panel", "primary", "pool", "rule")
    drops = defaultdict(list)
    for r in t["leave"]:
        drops[r["clock"], r["panel"], r["pool"]].append(val(r, "perPanel"))
    seeded = defaultdict(list)
    for r in t["seed_envelopes"]:
        seeded[r["clock"], r["panel"], r["primary"], r["pool"], r["rule"]].append(r)
    raw = index(t["depth"], "clock", "panel", "method", "depth")
    scales = index(t["projection"], "clock", "panel", "method", "scale")
    detail = index(t["contrasts"], "clock", "panel", "primary", "other")
    cal = defaultdict(list)
    for r in t["calibration"]:
        cal[r["clock"], r["panel"], r["method"], r["which"]].append(r)

    def env(b, k, group, *, common=False, native=False):
        rule = "common" if common or k in A.PANELS else "perPanel"
        return tab[b, k, A.NATIVE if native else method, group, rule]

    def stable(k, g):
        return k in D.CHECK and all(int(env(b, k, g)["pass95"]) == 1 for b in clocks)

    # Repeat the checks against input CSVs, independent of the original
    # in-memory floats. Rounded values must not be used to decide ties.
    decisions = index(t["decision"], "clock", "panel", "pool")
    for b in clocks:
        for k in levels:
            for g in D.POOLS:
                e = env(b, k, g)
                d = decisions[b, k, g]
                assert d["winner"] == e["winner"] and d["positive"] == e["positive"]
                assert d["pass95"] == (e["pass95"] if k in D.CHECK else "")
                agreement(val(d, "gain"), val(e, "gain"))
                agreement(val(e, "skill"), val(p[b, k, method], "skill"))
                candidate = seeded[b, k, method, g, e["rule"]]
                assert len(candidate) == len(A.SEEDS)
                assert {int(r["seed"]) for r in candidate} == set(A.SEEDS)
                assert sum(val(r, "gain") > 0 for r in candidate) == int(e["positive"])
                # Verify the selected reference by recomputing its risk
                # independently from the rounded single-model means.
                common = env(b, k, g, common=True)
                if common["winner"]:
                    agreement(val(common, "ref"), val(p[b, k, common["winner"]], "risk"))
                    agreement(val(common, "ref"), min(val(p[b, k, a], "risk") for a in A.POOLS[g]))
                if k in A.COMPOUNDS:
                    v = sum(w * val(env(b, j, g), "ref") for j, w in A.COMPOUNDS[k].items())
                    agreement(val(e, "ref"), v)
            if k in A.PANELS:
                c = cal[b, k, method, "all"]
                assert len(c) == len(A.SEEDS)
                agreement(weighted(c, "error"), val(p[b, k, method], "rmse"))
    for key, groups in (("practicalMatched", D.POOLS[:2]), ("includingCurrent", D.POOLS[:3]),
                        ("includingAll", D.POOLS)):
        passed = all(stable(k, g) for k in D.CORE for g in groups)
        assert passed == receipt["flags"][key]["transfer"]
        if n in (41, 42):
            continue
        broad = D.BROAD if n == 36 else D.CORE
        coverage = all(stable(k, g) for k in broad for g in groups) and all(
            val(env(b, k, g), "gain") > 0. for b in clocks for k in D.EXTRA for g in groups)
        assert coverage == receipt["flags"][key]["broad" if n == 36 else "includingMeasured"]

    parts = []
    write = parts.append

    def table(head, it):
        hdr = head.split("|")
        lines = ["|" + head + "|", "|" + "---|" * len(hdr)]
        for items in it:
            assert len(items) == len(hdr), (head, items)
            lines.append("|" + "|".join(str(x).replace("|", " / ") for x in items) + "|")
        assert len(lines) > 2, head
        write("\n".join(lines))

    write(f"# H{n} prospective results for {method}" if not toy else "# Synthetic layout test only")
    write("[Decision](DECISION.md) · [Scoring](SCORING.md) · [Verified return](return.json) · "
          "[Tables](report/) · [Reproduction](../frontier36/tables.py)")
    seen = ", ".join(k for k in D.CORE)
    passed = receipt["flags"]["practicalMatched"]["transfer"]
    write(f"**Primary transfer criterion {'passed' if passed else 'failed'}.** "
          f"The required rows are {seen}. Every one must beat matched and practical "
          "at both training budgets, with eight positive seed gains and a positive lower bound. "
          "Current adds new models and ablations. All includes even perturbed inputs.")
    write("Each query uses 75 exterior reports through frame 4. Error is the spatial RMS "
          "of the center 4 by 4 increment from frame 5 to 6, averaged over queries and seeds. "
          "Skill measures percent error reduction against Hold. Gains measure percent error "
          "reduction against the named comparator. Positive favors the row's primary. "
          "Compounds use the registered weighted mean of panel risks normalized by Hold. "
          "Each pool reselects the best comparator by panel, fitted seed and paired draw. "
          "Bracketed ranges give pointwise 95% intervals from 10,000 paired draws. "
          "Descriptive panels have no such intervals. NA denotes unavailable values. "
          "Very small values may round to signed zero.")
    write(f"Matched contains {len(A.POOLS['matched'])} readers with the same decision rule. "
          f"Practical contains {len(A.POOLS['practical'])} controls including Hold. "
          f"Current has {len(A.POOLS['current'])}. Versions often share weights. The two clocks "
          "use checkpoints of the same training path. Comparisons with different prediction "
          "runtimes do not establish equal total computation.")
    if n == 36:
        write("Transfer gives Smoke half the weight and each TIDE configuration one quarter. "
              "The paired TIDE starts represent related trials. Pressure and across are "
              "diagnostics. Star, CBL, Mesh and Nek do not support population intervals.")
    elif n == 41:
        write("Transfer gives Room half the weight. Each thermal condition has weight one sixth. "
              "All three Rayleigh numbers belong to one system. Resample the 36 rooms and "
              "the 24 thermal starts, linking the latter across control values.")
    elif n == 42:
        write("Transfer gives flame intensity, both cylinders together, FSI and foil equal weight. "
              "Velocity omits flame intensity and renormalizes. These are five apparatus settings. "
              "The FSI triplicates share four clusters. The 384 trained models are reused from H41. "
              "Only prediction time is additional here. No flame temperature or pressure is measured.")
    else:
        write("Transfer gives Room half the weight and each of the three related temperature "
              "conditions a sixth. Air, Piv, Mantle and the measured summary are descriptive. "
              "The three Rayleigh numbers are regimes of the same equations.")
    table("Pool|Stable primary rows|Stable replicated panels|Stable replicated panel names", (
        (g, f"{sum(stable(k, g) for k in D.CORE)}/{len(D.CORE)}",
         f"{sum(stable(k, g) for k in A.groups())}/{len(A.groups())}",
         ", ".join(k for k in A.groups() if stable(k, g)) or "None")
        for g in ("hold", "trace", "neural", "matched", "practical", "current", "all")))
    write(f"The neural row compares the full primary with {free}, which omits the neural input. "
          "The first count includes the required summaries. Neither count is a count of independent PDEs.")

    for b in clocks:
        write("## " + ("300 training seconds" if b == "time" else "32,768 updates"))
        table("Panel|Skill|vs Trace|vs AKR|vs no network|vs matched|vs practical|vs current", (
            (k, signed(p[b, k, method], "skill"), *(band(env(b, k, g))
             for g in ("trace", "stack", "neural", "matched", "practical", "current")))
            for k in order))
        write("AKR is FullAKR.Native. Each following leader is a point minimizer. "
              "Ties can occur, including equivalence to Hold. The seed count and range after "
              "cluster omission here use the practical pool. Counts of physical groups describe "
              "the inventory and need not represent independent trials.")
        table("Panel|Queries|Groups|Matched leader|Practical leader|Leader skill|Wins of 8|Omit one", (
            (k, queries, groups, env(b, k, "matched")["winner"], env(b, k, "practical")["winner"],
             signed(env(b, k, "practical"), "rivalSkill"), env(b, k, "practical")["positive"],
             range_text(drops[b, k, "practical"]))
            for k, queries, groups in zip(A.PANELS, A.COUNTS, A.GROUPS)))
        table("Summary|Pool|Single best|vs single best|vs panel leaders|Wins of 8 vs panels|Omit one vs panels", (
            (k, g, env(b, k, g, common=True)["winner"], band(env(b, k, g, common=True)),
             band(env(b, k, g)), env(b, k, g)["positive"], range_text(drops[b, k, g]))
            for k in A.COMPOUNDS for g in ("matched", "practical", "current")))
        write("### Where the improvement enters")
        write("All columns in the next table except the last two give skill against Hold. "
              "Native is the direct field. Full adds the common local action. The no-network "
              "control receives the same final rule as the primary. The next to last comparison "
              "uses the strongest reference native reader per panel. The last column gives "
              "the gain of the primary over Full. These ratios are not additive.")
        table("Panel|Native|Full|No network|Primary|Native vs best direct|Primary vs Full", (
            (k, *(signed(p[b, k, a], "skill") for a in (A.NATIVE, base + ".Full", free, method)),
             band(env(b, k, "bare", native=True)), band(p[b, k, base + ".Full"]))
            for k in order))
        if n in (41, 42):
            write("### Instrument, direct estimate and policy")
            write("Each column shows skill against Hold. ExactFront uses the fitted response "
                  "and falls back to zero. Sharp uses the narrow response, Pedestal the fixed "
                  "broad component and Combined the freely fitted broad component. These three "
                  "fall back to the proposed native field. Caution and Select are separate "
                  "decisions applied to the combined estimate.")
            columns = ("Free.ExactFront", "OrderDense.Sharp", "OrderDense.Pedestal",
                       method, "OrderDense.Caution", "OrderDense.Select", "Cone.Combined")
            table("Panel|" + "|".join(columns), (
                (k, *(signed(p[b, k, a], "skill") for a in columns)) for k in order))
        write("### Recovery decisions")
        write("Win is a strict improvement on Hold. Act is the fraction of nonzero forecasts. "
              "Prob is the predicted chance of a win. Skill uses the ratio of pooled means. "
              "Top half uses the registered selection separately per seed. Brier, ECE and AUC "
              "average within-seed scores, weighted by row count. A nonempty seed with "
              "undefined AUC makes that average unavailable.")
        def reliability():
            for k in A.PANELS:
                for pick in ("all", "active"):
                    c = cal[b, k, method, pick]
                    yield (k, pick, percent(c, "active"), percent(c, "prob"), percent(c, "win"),
                           *(fmt(weighted(c, key), 3) for key in ("brier", "ece", "auc")),
                           skill(c), skill(c, "retainedError", "retainedHold"))
        table("Panel|Subset|Act %|Prob %|Win %|Brier|ECE|AUC|Skill|Top half skill", reliability())

    write("## Mechanism checks at 300 training seconds")
    write("The full [paired](report/paired.csv), [contrast](report/contrasts.csv), "
          "[scale](report/projection.csv), [depth](report/depth.csv) and "
          "[stratified](report/strata_pool.csv) tables preserve both budgets.")
    b = "time"
    comparison = ("Chart.Early", "Chart.Impute", "Chart.Reflect") if n == 36 else (
        "Cone.Flip", "Cone.Delay", "Cone.Advance", "Cone.NoCone", "Cone.NoPhase", "Cone.NoSkip")
    if n in (41, 42):
        comparison = tuple("OrderDense." + x for x in (
            "Rewind", "ReverseDepth", "NoCoarse", "OrderNoCycle", "OrderNoPhase", "OrderStatic"))
    write(f"Each cell gives the gain of {A.NATIVE} over a frozen variant. "
          "A response to a perturbation alone cannot identify a physical mechanism.")
    table("Panel|" + "|".join(comparison), (
        (k, *(band(detail[b, k, A.NATIVE, other]) for other in comparison)) for k in order))
    if n == 36:
        view = ("Flight.Flip", "Flight.Delay", "Flight.Advance")
        write("The next rows apply the same procedure to Flight.Native.")
        table("Panel|" + "|".join(view), (
            (k, *(band(detail[b, k, "Flight.Native", other]) for other in view)) for k in order))
    write(f"Native depth diagnostics use all four temporal increments for {base}. "
          "Temporal scores compare component RMS to zero. Phase scores concern the first "
          "harmonic and are unavailable without support. They are distinct from the "
          "final increment and from the decision rule.")
    table("Panel|Depth|Skill|DC|First|Nyquist|Coherence|Absolute|Relative|Quadrature", (
        (k, j, *(signed(raw[b, k, base, j], q, 3) for q in (
            "skill", "dcSkill", "fundamentalSkill", "nyquistSkill",
            "coherence", "absolute", "relative", "quadrature")))
        for k in A.PANELS for j in ("1", "5")))
    write("Each of four orthogonal field components is assessed on its own. Signed limit "
          "fits one scalar with knowledge of each true target. It is a retrospective direction "
          "diagnostic, unavailable at inference. Cosines exclude zero support. A high value of "
          "the limit for the one-dimensional mean is automatic on nonzero predictions.")
    table("Panel|Component|Native skill|Native cosine|Native signed limit|Full skill|Final skill|Final active %", (
        (k, scale, *(signed(scales[b, k, A.NATIVE, scale], j, 3)
                     for j in ("skill", "meanCos", "signedLimit")),
         signed(scales[b, k, base + ".Full", scale], "skill"),
         signed(scales[b, k, method, scale], "skill"),
         fmt(100 * val(scales[b, k, method, scale], "active"), 1))
        for k in A.PANELS for scale in ("mean", "row", "column", "interaction")))
    if n in (41, 42):
        write("### Retrained controls and nominal conditions")
        variants = ("OrderNoCycle.Native", "OrderNoPhase.Native", "OrderNoLift.Native",
                    "OrderHybrid.Native", "AxisMulti.Native", "Cone.Native")
        table("Panel|" + "|".join(variants), (
            (k, *(band(detail[b, k, A.NATIVE, other]) for other in variants)) for k in order))
        write("These are gains of the native estimator over retrained alternatives. "
              "Training a different width or loss changes the interpretation of an ablation. "
              "The following subgroups are descriptive. Positive seeds are counted against "
              "the lowest risk practical control by seed.")
        table("Panel|Condition|Windows|Primary skill|Practical leader|Leader skill|Gain|Positive seeds", (
            (r["panel"], r["scope"], r["n"], signed(r, "skill"), r["winner"],
             signed(r, "rivalSkill"), signed(r), r["positive"]) for r in t["strata_pool"]
            if r["clock"] == b and r["pool"] == "practical"))
    if n == 38:
        write("### Source support and observed wins")
        write("Groups of nonzero forecasts use thresholds .005, .025 and .075 on the source "
              "lower improvement proxy. Aggregation weights each seed by its number of events. "
              "Mass is the fraction of all panel forecasts. The regret column compares with "
              "an oracle choosing Hold or Full for each example, as percent of local Hold error. "
              "It can be negative. This oracle is not the best arbitrary point estimate.")
        def gates():
            bag = defaultdict(list)
            for r in t["rule"]:
                if r["clock"] == b and r["method"] == method:
                    bag[r["panel"], r["group"]].append(r)
            for k, count0 in zip(A.PANELS, A.COUNTS):
                total = 0
                for tag in ("abstain", "low", "middle", "high", "highest"):
                    z = bag[k, tag]
                    assert len(z) == len(A.SEEDS)
                    freq = sum(map(count, z))
                    total += freq
                    h = weighted(z, "hold")
                    yield (k, tag, fmt(100 * freq / count0 / len(A.SEEDS)),
                           percent(z, "forecastWin"), percent(z, "win"),
                           skill(z, "unfiltered"), skill(z), percent(z, "rescue"),
                           percent(z, "lost"), fmt(100 * weighted(z, "regret") / h) if h > 0 else "NA")
                assert total == count0 * len(A.SEEDS)
        table("Panel|Group|Mass %|Predicted win %|Actual win %|Full skill|Final skill|Rescue %|Lost %|Regret", gates())
        write("### Exterior versus interior")
        write("For Level and Change, exterior gain compares the withheld edge residual with "
              "its reference. For Packet and Moving it compares the exterior fit deficit "
              "after refinement to the grid deficit. Outside win is a strict improvement in "
              "that exterior criterion. Mismatch is its intersection with failure to beat "
              "Hold in the center, as a percentage of all examples. Upper half uses the "
              "preregistered exterior statistic, including fractional ties.")
        ext = index(t["external"], "panel", "method", "subset")
        def exterior():
            for k in A.PANELS:
                for m in ("Level", "Change", "Packet", "Moving"):
                    a = ext[k, m, "all"]
                    yield (k, m, signed(a, "externalGain"), percent([a], "prefixSuccess"),
                           percent([a], "mismatch"), signed(a, "first"), signed(a, "skill"),
                           signed(ext[k, m, "lowerHalf"], "skill"), signed(ext[k, m, "upperHalf"], "skill"))
        table("Panel|Method|Exterior gain|Outside win %|Mismatch %|Reference skill|Interior skill|Lower|Upper", exterior())
    if not toy:
        z = [r for r in t["training"] if r["clock"] == "time"]
        assert len(z) == 384 and len(t["stages"]) == 8
        elapsed = sum(val(r, "sharedFitSeconds") for r in z)
        costs = sum(val(r, "sharedTotalSeconds") for r in z)
        inference = sum(val(r, "prediction") for r in t["stages"])
        write("## Resource account")
        write(f"The 384 shared paths used {elapsed/3600:.3f} summed fit hours and "
              f"{costs/3600:.3f} summed hours under the recorded total path timers. "
              f"The eight prediction jobs used {inference/3600:.3f} summed hours. "
              "These figures are not wall time. Each path enters once. Consult "
              "[training](report/training.csv), [stages](report/stages.csv) and "
              "[inference](report/inference.csv) for the separate timings.")
        def resource():
            for model in A.MODELS:
                g = [r for r in z if r["model"] == model]
                h = [r for r in t["training"] if r["clock"] == "fixed" and r["model"] == model]
                assert len(h) == len(g) == 8
                assert len({r["parameters"] for r in g}) == 1
                yield (model, g[0]["parameters"], min(int(r["steps"]) for r in g),
                        max(int(r["steps"]) for r in g), range_text([val(r, "seconds") for r in h]),
                        fmt(max(val(r, "peakBytes") for r in g) / 2**30, 3))
        table("Model|Parameters|Min steps at 300 s|Max steps at 300 s|Seconds at fixed steps|Peak GiB", resource())
    result = "\n\n".join(parts) + "\n"
    if n == 42:
        return result.replace("[Scoring](SCORING.md)", "[Scoring](REPRODUCE.md)")
    return result


if __name__ == "__main__":
    assert len(sys.argv) == 2
    root = Path(sys.argv[1])
    tag = {"frontier36": 36, "pulse38": 38, "span41": 41, "trial42": 42}[root.name]
    content = card(root, tag).encode("utf8")
    dest = root / "TABLES.md"
    if dest.exists():
        assert dest.read_bytes() == content
    else:
        dest.write_bytes(content)
    print(tag, len(content), sha256(content).hexdigest())
