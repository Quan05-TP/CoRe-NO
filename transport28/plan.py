"""A single deployment layout. Reuse the exact H26 worker definitions."""
from pathlib import Path
import json
import zipfile
import numpy as np
from horizon27 import plan as Y
P = Y.P

H, I, R, Q = P.H, P.I, P.R, P.Q
WEIGHTS = "930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1"
MODE = "Thermal1Now"
PANELS = ("Wave-Layer","Wave-Gauss","Periodic","Maze","DEIM","PIV")
LENGTHS = (384,384,528,200,28,320)
EXPERIMENTS = ("1p1e5","1p6e4","2e4","2p5e5","5p1e5")
N = sum(LENGTHS)
CUT = {k:slice(sum(LENGTHS[:j]), sum(LENGTHS[:j+1])) for j,k in enumerate(PANELS)}
GROUPS = dict(CUT)
for i,k in enumerate(EXPERIMENTS):
    start = CUT["PIV"].start + 64*i
    GROUPS["PIV"+k] = slice(start,start+64)
ORDER = np.random.RandomState(281224).permutation(N)
UNITS = ((1.,0.),(1.,.5),(.1,.21))
RESTORE = np.concatenate([np.argsort(ORDER)+N*i for i in range(len(UNITS))])
COUNT = len(RESTORE)
RECORD = "all_predictions28.json"
TRACES = ("Trace","TraceJ0")
ADDED = ()
METHODS = ADDED + P.ALL
ARMS = tuple(a+"."+v for a in METHODS for v in R.VERSIONS)+R.REF
SIZE = len(METHODS)*len(P.SEEDS)*len(P.CLOCKS)
assert P.MODES == ("Twelve", MODE) and N == 1844 and COUNT == 5532
assert R.REF == ("Hold", *TRACES, *R.NUMERIC)


def transform(x):
    assert x.shape == (N,75) and x.dtype==np.float32 and np.isfinite(x).all()
    return np.vstack([np.asarray(x*a+b,dtype="f4") for a,b in UNITS])


def training(slot):
    assert slot in range(8)
    return [(MODE,ADDED[(j+slot)%len(ADDED)],P.SEEDS[slot]) for j in range(len(ADDED))]


def jobs(slot):
    for i,item in enumerate(training(slot)):
        for b in P.CLOCKS:
            yield slot,i,item,b
    yield from Y.jobs(slot)


def inventory():
    return [(j, *q) for j in range(8) for q in jobs(j)]


def check():
    Y.check()
    pairs = inventory()
    assert all(len(list(jobs(j))) == SIZE//8 for j in range(8))
    assert all(m == MODE for slot, source, _, (m,a,s), b in pairs)
    expected = {((MODE,a,s),b) for a in METHODS for s in P.SEEDS for b in P.CLOCKS}
    assert len(pairs) == len(expected) == SIZE
    assert expected == {q[-2:] for q in pairs}
    assert np.array_equal(ORDER[RESTORE[:N]], np.arange(N))
    assert np.array_equal(np.sort(RESTORE),np.arange(COUNT))


def matrix(root, pin):
    return Q.masked(root/"external28", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external28"
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == [MODE+".npy", "locked.json"]
        assert z.testzip() is None
        for key in z.namelist():
            f = folder/key
            b = z.read(key)
            if not f.exists():
                with f.open("xb") as fp:
                    fp.write(b)
            assert f.read_bytes() == b
    x = matrix(root, pin)
    assert I.tag(x) == json.loads((folder/"locked.json").read_bytes())["arrays"][MODE]["array"]
    check()
    return I.tag(x)


def outputs(home, code):
    return home/("pressure28_"+code[:10])


def names():
    records = {R.key(*item,b) for _,_,i,item,b in inventory()}
    numeric = {MODE+"_"+a+".npz" for a in R.NUMERIC}
    assert len(records) == SIZE
    return {k+".npz" for k in records} | numeric, {k+".json" for k in records}, numeric
