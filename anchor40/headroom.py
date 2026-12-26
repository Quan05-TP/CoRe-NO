"""Retrospective diagnostic. Uses labels from other clusters of the SAME panel.

No results here are predictions of the formal exterior-only experiment.
Folds exclude entire trajectories, including all offsets. Use a few
fixed penalties and a cluster-sign negative control.
"""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits


def released(n, run, packet):
    if n == 36:
        from frontier36 import evaluate as Q
    elif n == 38:
        from pulse38 import evaluate as Q
    else:
        raise KeyError(n)
    A, R = Q.A, Q.R
    base = Path(Q.__file__).parent
    # Do not expose a pending evaluation. Recheck the published receipt first.
    receipt = R.read(base/"return.json")
    header = receipt["header"]
    assert header["mask"] == Q.MASK and header["code"] == Q.CODE
    assert R.checksum(run/"readings.npy") == Q.MASK
    lo, y, doc, cpu, sha = Q.unpack(packet, header["request"], header["commitment"])
    assert sha == header["target"] and R.read(base/"commitment"/"archive.json")["pin"] == header["commitment"]
    x = np.load(run/"readings.npy", allow_pickle=False)[lo.order]
    assert x.shape == (A.RECORDS,75)
    with np.load(packet, allow_pickle=False) as b:
        labels = b["labels"]
    for key, cut in lo.slices.items():
        assert (labels[cut,0] == key).all()
        with (base/"report"/"paired.csv").open() as stream:
            a = [row for row in csv.DictReader(stream)
                 if row["method"] == "Trace" and row["panel"] == key and row["clock"] == "fixed"]
        target = y[cut].astype(float)
        # Recompute the stored diagnostic as a check against a possible permutation.
        np.testing.assert_allclose(float(a[0]["rmse"]), rms(cpu["Trace"][lo.order[cut]]-target[:, R.CORE]).mean(),
                                   rtol=1.e-10, atol=1.e-24)
        yield key, x[cut].astype(float), target, labels[cut,2], labels[cut,1]


def rms(x):
    return np.sqrt((x*x).mean(-1))


def features(x):
    from inverse29.generators import grid
    coord = grid("Thermal1Now")[:75]
    d = {tuple(v):i for i, v in enumerate(coord)}
    i, j = np.array([(v,d[a,b,t-1]) for (a,b,t),v in d.items() if (a,b,t-1) in d]).T
    motion = x[:,i] - x[:,j]
    power = rms(motion)[:,None].clip(min=1.e-22)
    level = x - x.mean(1, keepdims=True)
    unit = lambda z: z / np.linalg.norm(z, axis=1, keepdims=True).clip(min=1.e-22)
    return power, np.column_stack([unit(level),unit(motion)]) * (2.**-.5)


def folds(c):
    # Exactly one held cluster per fold for <=32 clusters. Otherwise
    # use 8 balanced folds; observations within any cluster stay together.
    g, i = np.unique(c, return_inverse=True)
    group = i.ravel() % (len(g) if len(g) <= 32 else 8)
    assert len(g) > 1
    for u in np.unique(group):
        a, b = np.flatnonzero(group != u), np.flatnonzero(group == u)
        assert set(c[a]).isdisjoint(c[b])
        yield a,b


def kernel(f, kind):
    v = f @ f.T
    if kind == "Linear":
        return v
    if kind == "Cubic":
        return v**3
    raise KeyError(kind)


def fit(train_x, train_y, test_x, penalty):
    # Kernel ridge with no intercept. Penalties are relative to the source
    # diagonal scale, always <=1 here. All solves in float64.
    return test_x @ np.linalg.solve(train_x + penalty*np.eye(len(train_x)), train_y)


def predict(x, y, groups):
    # y is the released four-increment strip. All depths share one solve.
    s,f = features(x)
    density = rms(y[:, -40:])[:,None]
    sy = y / s
    bounded = sy / np.maximum(1., density/(4.*s))
    rows = {}
    for kind in ("Linear","Cubic"):
        gram = kernel(f,kind) if kind == 'Cubic' and len(x) < 2000 else None
        for l in (.03,.3,3.):
            z = np.empty_like(y)
            null = np.empty_like(y)
            rng = np.random.default_rng(40202)
            for a,b in folds(groups):
                # A random sign for each training *cluster*, preserving its windows.
                _, ix = np.unique(groups[a],return_inverse=True)
                sign = rng.choice((-1.,1.), size=ix.max()+1)[ix.ravel()]
                output = np.column_stack([bounded[a],bounded[a]*sign[:,None]])
                if kind == "Linear":
                    g = f[a]
                    m = np.linalg.solve(g.T @ g+l*np.eye(g.shape[1]),g.T@output)
                    val = f[b] @ m
                elif gram is None:
                    # A training-only subset for larger cubic systems.
                    u = np.random.default_rng(40341).choice(a,384,replace=False)
                    A = (f[a] @ f[u].T)**3
                    K = (f[u] @ f[u].T)**3
                    m = np.linalg.solve(A.T @ A+l*K+1.e-9*np.eye(len(u)), A.T@output)
                    val = ((f[b] @ f[u].T)**3) @ m
                else:
                    val = fit(gram[np.ix_(a,a)],output,gram[np.ix_(b,a)],l)
                z[b], null[b] = np.split(s[b]*val, 2, axis=-1)
            name = kind+str(l)
            rows[name] = z
            rows["Null"+name] = null
    # Unconditional population direction and physical magnitude templates.
    const = np.empty_like(y)
    rel = np.empty_like(y)
    for a,b in folds(groups):
        const[b] = y[a].mean(0)
        rel[b] = bounded[a].mean(0)*s[b]
    rows["LevelMean"] = const
    rows["ScaledMean"] = rel
    return rows


def describe(y,z):
    a,b = rms(y),rms(z)
    cos = np.divide((y*z).mean(-1),a*b,out=np.zeros_like(a),where=(a*b)>0.).clip(-1.,1.)
    base = a.mean()
    if base == 0:
        return dict(hold=0.,skill="",size="",cos="",positive="",sign="",oracle="")
    return dict(hold=base,skill=100.*(1.-rms(y-z).mean()/base),size=b.mean()/base,cos=cos.mean(),
                positive=(cos>0.).mean(),sign=np.sign(cos).mean(),
                oracle=100.*(1.-(a*np.sqrt(1.-cos.clip(min=0.)**2)).mean()/base))


def metrics(y, p, name):
    from frontier36.receipt import CORE
    for tag, j in (("Core",CORE),("NearLast",np.arange(120,160).reshape(4,10)[:,[0,9]].ravel()),
                   ("DeepLast",np.arange(120,160).reshape(4,10)[:,[4,5]].ravel()),
                   ("DeepKnown",np.arange(80).reshape(8,10)[:,[4,5]].ravel())):
        for label,z in p.items():
            yield dict(panel=name, scope=tag, model=label, n=len(y), **describe(y[:,j],z[:,j]))


def run(n, folder, packet, dest):
    if n==36:
        from frontier36 import protocol as A
    else:
        from pulse38 import protocol as A
    rows = []
    with threadpool_limits(1):
        for key,x,y,g,ids in released(n,folder,packet):
            if key not in A.groups():
                continue
            pred = predict(x,y,g)
            rows.extend(metrics(y,pred,key))
            print(key, len(x), len(set(g)), flush=True)
    with dest.open("x", newline="") as out:
        writer = csv.DictWriter(out,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(float(v),".10g") if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})
