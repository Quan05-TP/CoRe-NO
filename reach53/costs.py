"""Compute ledger for the two clocks. Requires only hashed metadata, no targets."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from . import protocol as p
from .archive import get, put, stamp
from .catalogue import expected
from .auxiliary import READOUT, CHOOSER
from .recoverable import TRIALS
from .schedule import search_schedule, label
from .tables import export
from .audit import SLOTS, protocol_digest


def checked(path, digest):
    if stamp(path) != digest:
        raise ValueError(("metadata drift", path))
    return get(path)


def metadata(main, aux, base, more, design, extra):
    for root, methods, doc in [(base, p.SEARCH, main["tuning"]),
                               (more, TRIALS, main["tuning"]),
                               (extra, READOUT, aux)]:
        ref = doc["search"]
        for slot, agenda in enumerate(search_schedule(methods)):
            for method, seed, rate in agenda:
                name = label(method, seed, rate)
                x = checked(root / "search" / (name+".json"), ref[name])
                yield "search", "", slot, x, x["training"]
        fitted = (aux if root == extra else main["fits"])["models"]
        for slot in SLOTS:
            for method in methods:
                name = f"{method}_{slot}"
                x = checked(root / "models" / (name+".json"), fitted[name]["meta"])
                yield "reader", "", slot, x, x["training"]
    for slot in SLOTS:
        for tick in p.MILESTONES:
            for root, readers, policies, doc in [
                    (design, p.READERS, p.POLICY, main["policies"]),
                    (extra, (p.NOMINEE,), CHOOSER, aux)]:
                for m in readers:
                    tag = f"{m}_{tick}"
                    for policy in policies:
                        name = f"{tag}/{policy}{slot}"
                        x = checked(root / (name+".json"), doc["models"][name]["meta"])
                        yield "selector", tag, slot, x, x["bank"]


def detail(stage, tag, slot, row, bank):
    a = row["stats"]
    count, cost = a["used"]["time"]
    updates, fixed = a["used"]["fixed"]
    if not (0 < cost <= a["limit"] and 0 < fixed <= a["seconds"] and
            cost <= a["seconds"] and updates == a["steps"] and count > 0):
        raise ValueError("invalid checkpoint or duration")
    return (stage, tag, a["model"], slot, a["seed"], a["lr"], a["batch"],
            a["parameters"], a["peak_bytes"], a["setup"], a["limit"], count, cost,
            updates, fixed, a["seconds"], row.get("evaluation",""), bank, a["draw"])


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r[:3]].append(r)
    for key, subset in sorted(groups.items()):
        if len({q[7] for q in subset}) != 1:
            raise ValueError(("parameter mismatch",key))
        yield (*key, len(subset), subset[0][7], *(median(q[j] for q in subset)
              for j in [8,9,11,12,13,14,15]), sum(q[15] for q in subset))


def timing(panel, name, row):
    n = expected(panel)
    if name == "classical":
        return "cpu_joint", "six_kernels", "", "", len(p.CELLS)*n, sum(row["seconds"])
    m, slot, tick = name.rsplit("_", 2)
    if m == "legacy":
        return "cpu_legacy", "Lift", slot, tick, n, row["seconds"]
    if m.startswith("order_"):
        pairs = row["seconds"]
        return "gpu_joint_choice", m[6:], slot, tick, 6*n, sum(a+b for a,b in pairs)
    if m.startswith("pay_"):
        return "gpu_all_pairs", m[4:], slot, tick, 6*45*n, sum(a for a,_ in row["seconds"])
    if m == "order":
        return "gpu_extra_joint_choice", p.NOMINEE, slot, tick, 6*n, row["seconds"]
    assert row["rows"] == len(p.CELLS)*n and row["batch"] == 128
    return "gpu_reader", m, slot, tick, row["rows"], row["seconds"]


def dispatch(main, aux, nominal, active, static, extra):
    for doc, is_extra in [(main, False), (aux, True)]:
        for key, digest in sorted(doc["predictions"]["files"].items()):
            panel, name = key.split("/")
            if is_extra:
                root = extra
            elif name.startswith(("order_","pay_")):
                root = active
            elif name.startswith(("legacy_","classical.")):
                root = static
            else:
                root = nominal
            row = checked(root/key, digest)
            op, method, slot, tick, n, sec = timing(panel, name[:-5], row)
            yield (op, method, slot, tick, panel, n, sec, 1e6*sec/n)


def speeds(rows):
    groups = defaultdict(list)
    for op, method, slot, tick, panel, n, sec, _ in rows:
        groups[op, method, tick].append((slot,n,sec))
    for key, block in sorted(groups.items()):
        slots = set(q[0] for q in block)
        n = sum(q[1] for q in block)
        t = sum(q[2] for q in block)
        durations = [1e6*sum(c for i,_,c in block if i==s) /
                     sum(k for i,k,_ in block if i==s) for s in slots]
        yield (*key,len(slots),n,t,t*1e6/n,median(durations),min(durations),max(durations))


def preprocessing(main, base, design, nominal, extra):
    for stage, size in [(3,64),(4,8),(5,128),(6,16)]:
        for slot, code in enumerate(main["shards"][str(stage)]["shards"]):
            a = checked(base/"banks"/f"data_{stage}_{slot}_8_{size}.json", code)
            yield ("source",str(stage),slot,a["size"],a["seconds"])
    for key, code in main["policies"]["banks"].items():
        a = checked(design/(key+".json"), code)
        tag = key.split("/")[0]
        yield ("labels_with_validation",tag,a["slot"],a["rows"]+a["validation_rows"],a["seconds"])
        if tag.startswith(p.NOMINEE+"_"):
            b = get(extra/(key+".json"))
            assert b["input"]==code and b["bank"]==a["train"]
            yield ("rebuild_training_labels",tag,a["slot"],a["rows"],b["seconds"])
    for key, code in main["predictions"]["calibrations"].items():
        a = checked(nominal/"calibration"/(key+".json"), code)
        method,slot,tick = key.rsplit("_",2)
        yield ("calibration",method+"_"+tick,int(slot),a["n"],a["seconds"])


def ledger(dest, primary, secondary, base, more, design, nominal, active, static, extra):
    main, aux = get(primary), get(secondary)
    assert main["protocol"]==protocol_digest() and aux["primary"]==stamp(primary)
    dest.mkdir(parents=True,exist_ok=True)
    rows = [detail(*q) for q in metadata(main,aux,base,more,design,extra)]
    counts = {key:sum(q[0]==key for q in rows) for key in ["search","reader","selector"]}
    assert counts == dict(search=264, reader=352, selector=256)
    export(dest/"fits.csv",["stage","consumer","method","slot","seed","lr","batch",
           "params","peak_bytes","setup_s","limit_s","steps_time","used_time_s",
           "steps_fixed","used_fixed_s","training_s","validation_s","data_sha","prefix_sha"],rows)
    export(dest/"training.csv",["stage","consumer","method","runs","params","peak_bytes",
           "setup_s","steps_time","used_time_s","steps_fixed","used_fixed_s","training_s",
           "training_sum_s"],summary(rows))
    costs = list(dispatch(main,aux,nominal,active,static,extra))
    assert len(costs)==4518+288
    export(dest/"batch.csv",["operation","method","slot","clock","panel","rows","s","us_per_row"],costs)
    export(dest/"speed.csv",["operation","method","clock","seeds","rows","s","avg_us","median_us",
           "min_us","max_us"],speeds(costs))
    prep = list(preprocessing(main,base,design,nominal,extra))
    export(dest/"prep.csv",["stage","condition","slot","rows","s"],prep)
    totals = dict(fits=counts,files=len(costs),primary=stamp(primary),secondary=stamp(secondary),
                  fit_hours={k:sum(q[15] for q in rows if q[0]==k)/3600 for k in counts},
                  eval_hours={k:sum(q[6] for q in costs if q[0]==k)/3600 for k in sorted(set(x[0] for x in costs))},
                  prep_hours={k:sum(q[4] for q in prep if q[0]==k)/3600 for k in sorted(set(x[0] for x in prep))})
    put(dest/"costs.json",totals)
    print(totals,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("requires assertions")
    ledger(*map(Path,sys.argv[1:]))
