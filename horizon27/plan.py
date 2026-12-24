"""A single deployment layout. Reuse the exact H26 worker definitions."""
from pathlib import Path
import json
import zipfile
import numpy as np
from response26 import plan as P

H, I, R, Q = P.H, P.I, P.R, P.Q
WEIGHTS = "930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1"
MODE = "Thermal1Now"
PRIMARY = ("Periodic", "Hamburg", "Spectral", "Infrared")
PANELS = (*PRIMARY, "Maze")
LENGTHS = (528, 12, 19, 1339, 200)
N = sum(LENGTHS)
SIZE = len(P.ALL)*len(P.SEEDS)*len(P.CLOCKS)
CUT = {k:slice(sum(LENGTHS[:j]), sum(LENGTHS[:j+1])) for j,k in enumerate(PANELS)}
GROUPS = {**CUT, "Ra1e8":slice(528,537), "Ra1e9":slice(537,540)}
# Stable portable order, internal group restoration only in the scorer.
ORDER = np.random.RandomState(2701224).permutation(N)
RESTORE = np.argsort(ORDER)
RECORD = "all_predictions27.json"
TRACES = ("Trace", "TraceJ0")
ARMS = P.READERS+R.REF
assert P.MODES == ("Twelve", MODE) and SIZE == 960 and N == 2098
assert ARMS[0] == P.CHOICE and R.REF == ("Hold", *TRACES, *R.NUMERIC)


def jobs(slot):
    if slot not in range(8):
        raise ValueError(slot)
    # Both cards in a pair consume the odd card's Thermal1Now fits.
    # Source training slot and inference slot are separate audit fields.
    source = slot | 1
    for j, (index, item) in enumerate(P.alljobs(source)):
        if j % 2 == slot % 2:
            for clock in P.CLOCKS:
                yield source, index, item, clock


def inventory():
    return [(j, *q) for j in range(8) for q in jobs(j)]


def check():
    P.check()
    pairs = inventory()
    assert all(len(list(jobs(j))) == SIZE//8 for j in range(8))
    assert all(m == MODE and (slot | 1) == source for slot, source, _, (m,a,s), b in pairs)
    expected = {(index, i, item, b) for index,i,item,b in P.inventory() if item[0] == MODE}
    assert len(pairs) == len(expected) == SIZE
    assert expected == {q[1:] for q in pairs}
    assert np.array_equal(ORDER[RESTORE], np.arange(N))


def matrix(root, pin):
    return Q.masked(root/"external27", MODE, pin, N)


def transfer(archive, root, pin, digest):
    assert H.checksum(archive) == digest
    folder = root/"external27"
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
    return home/("pressure27_"+code[:10])


def names():
    records = {R.key(*item,b) for _,_,i,item,b in inventory()}
    numeric = {MODE+"_"+a+".npz" for a in R.NUMERIC}
    assert len(records) == SIZE
    return {k+".npz" for k in records} | numeric, {k+".json" for k in records}, numeric
