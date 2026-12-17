"""Paired HX audit summaries, control contrasts and coordinate-only sensitivity."""
from .hx_swirl_run import (ARMS, CAP, PANELS, PRIMARY, SEEDS, argparse, digest, hx_swirl,
                           json, load, np, paths, pins, reference, Path)
import csv
from itertools import product


def inspect(root, out):
    audit = out/"audit"
    plan = json.loads((audit/"plan.json").read_text())
    if ((audit/"complete").read_text() != "ok" or plan["pins"] != pins() or
            plan["hashes"] != [digest(f) for f in paths(root, "HX")] or
            plan["seeds"] != list(SEEDS) or plan["arms"] != list(ARMS) or
            plan["primary"] != PRIMARY or plan["discovery_seed"] != 95009 or
            plan["batch"] != 16 or plan["sensors"] != 0 or plan["nodes"] != 627 or
            plan["references"] != 16 or plan["sites"] != 40 or plan["cap_seconds"] != CAP or
            plan["panels"] != {k: list(v) for k, v in PANELS.items()}):
        raise ValueError("protocol or source changed")
    expected = set(product(("repeat", "previous_half"), SEEDS, ARMS))
    expected.update(product(("discovery",), [95009], ARMS))
    data, signatures, order = {}, {}, {}
    with (audit/"rows.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            name, seed, arm = k = r["panel"], r["seed"], r["arm"]
            expected.remove(k)
            lo, hi = PANELS[name]
            channels = np.asarray(r["channel"])
            errors = np.sqrt((channels**2).mean(1))
            if (channels.shape != (hi-lo, 4) or not np.isfinite(channels).all() or
                    np.min(channels) < 0. or not np.allclose(errors, r["groups"], atol=1.e-10) or
                    abs(errors.mean()-r["rmse"]) > 1.e-10 or not 0 < r["seconds"] <= CAP or
                    signatures.setdefault((name, seed), r["inputs"]) != r["inputs"] or
                    order.setdefault(name, r["order"]) != r["order"] or
                    len(set(r["order"])) != hi-lo):
                raise ValueError(f"unpaired or invalid row {k}")
            data[k] = r
    if expected or len(set().union(*order.values())) != 154:
        raise ValueError("missing rows or development overlap")
    return data


def paired(data, names, seeds):
    rng = np.random.default_rng(61711)
    n = len(seeds)
    k = sum(PANELS[p][1]-PANELS[p][0] for p in names)
    u = rng.multinomial(n, np.ones(n)/n, 10000)/n
    v = rng.multinomial(k, np.ones(k)/k, 10000)/k
    panel = names[0] if len(names) == 1 else "pooled_138"

    def groups(m, field):
        return np.array([np.concatenate([data[p, s, m][field] for p in names]) for s in seeds])

    def interval(source, control):
        pct = lambda a, b: 100.*(1.-a/b)
        sample = pct(((u@source)*v).sum(1), ((u@control)*v).sum(1))
        lo, hi = np.quantile(sample, [.025, .975])
        return (pct(source.mean(), control.mean()), lo, hi,
                int((source.mean(1) < control.mean(1)).sum()),
                int((source.mean(0) < control.mean(0)).sum()))

    main = groups(PRIMARY, "groups")
    pressure = groups(PRIMARY, "channel")[:, :, 0]
    for m in ARMS:
        scores = groups(m, "groups")
        ch = groups(m, "channel")
        dt = np.array([sum(data[p, s, m]["seconds"] for p in names) for s in seeds])
        row = dict(panel=panel, model=m, seeds=n, objects=k, rmse=scores.mean(),
                   seconds=dt.mean(), max_seconds=dt.max(), seconds_per_object=dt.mean()/k)
        for j, x in enumerate(ch.mean((0, 1))):
            row[f"ch{j}"] = x
        for label, target, ctl in (("total", main, scores), ("pressure", pressure, ch[:, :, 0])):
            for key, value in zip(("gain", "lo", "hi", "seed_wins", "object_wins"), interval(target, ctl)):
                row[f"{label}_{key}"] = value
        yield row


def mesh_check(b):
    """Intentionally discard points to expose finite cloud or missing slit failure."""
    base = hx_swirl.gap(b)
    rng = np.random.default_rng(61961)
    for n in (627, 314, 157, 78):
        for jitter in (0., .005):
            results = []
            for _ in range(100):
                loc = b[rng.choice(len(b), n, replace=False)]
                loc = loc + jitter*rng.normal(size=loc.shape)
                try:
                    g = hx_swirl.gap(loc)
                except ValueError:
                    results.append((False, False))
                    continue
                gap_width = base["right"]-base["left"]
                faithful = (g["axis"] == base["axis"] and g["sign"] == base["sign"] and
                            all(abs(g[k]-base[k]) <= gap_width/4 for k in ("left", "right")))
                results.append((True, faithful))
            yield dict(nodes=n, jitter_in_radii=jitter, trials=len(results),
                       accepted=sum(t[0] for t in results), recovered=sum(t[1] for t in results))


def physical_check(root, data):
    # The first 16 discovery examples are explicitly post hoc. No values
    # computed here are used to fit, choose or correct an evaluation arm.
    train, query, truth, _, _ = load(root)
    s = reference(train, 95009, "full")
    z = {k: v[:16] for k, v in query.items()}
    b = 2.*z["q"][0].astype(float)-1.
    geo = hx_swirl.gap(b)
    points = hx_swirl.frame(b, geo)
    width = geo["right"]-geo["left"]
    mask = np.abs(points[:, 1]) < .5*geo["extent"]
    front = mask & (np.abs(points[:, 0]-geo["left"]) < width/10.)
    back = mask & (np.abs(points[:, 0]-geo["right"]) < width/10.)
    zero = np.all(truth[:16, :, 1:] == 0., axis=(0, 2))
    near = (np.abs(points[:, 0, None]-[geo["left"], geo["right"]]).min(1) < width/10.)
    jump = {}
    for m in ("observed", PRIMARY, "mirror", "split_kernel", "centrifugal", "wall_only"):
        y = truth[:16] if m == "observed" else hx_swirl.predict(s, z, m)[0]
        up, down = (y[:, ids, 0].mean(1) for ids in (front, back))
        jump[m] = dict(front=float(up.mean()), back=float(down.mean()), jump=float((up-down).mean()))
    stats = {}
    for method, key in ((PRIMARY, "fast_r2"), (PRIMARY, "slope"), (PRIMARY, "increment"),
                        ("centrifugal", "rigid_r2")):
        values = np.concatenate([data[p, seed, method]["diag"][key]
                                 for p in ("repeat", "previous_half") for seed in SEEDS])
        stats[key] = dict(mean=float(values.mean()), min=float(values.min()), max=float(values.max()))
    return dict(geometry=geo, front_count=int(front.sum()), back_count=int(back.sum()),
                exact_zero_velocity=int(zero.sum()), near_insert=int(near.sum()),
                near_and_zero=int((near & zero).sum()), pressure_discovery=jump, diagnostics_138=stats)


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root, out):
    data = inspect(root, out)
    rows = []
    for names, seeds in ((("discovery",), (95009,)), (("repeat",), SEEDS),
                         (("previous_half",), SEEDS), (("repeat", "previous_half"), SEEDS)):
        rows.extend(paired(data, names, seeds))
    with np.load(root/"HXN"/"val.npz", allow_pickle=False) as f:
        q = f["q"].astype(float)
        b = 2.*q[np.max(abs(q-.5), axis=1) <= np.sqrt(.2)/2]-1.
    geo = list(mesh_check(b))
    stats = physical_check(root, data)
    save(out/"paired.csv", rows)
    save(out/"geometry_check.csv", geo)
    with (out/"physical_check.json").open("x", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    report(a.root, a.out)
