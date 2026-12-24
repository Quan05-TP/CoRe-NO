"""Keep response labels and all deployment histories in separate locations."""
from pathlib import Path
import hashlib
import json
import numpy as np
from continuum25 import material as E, intake as I, handoff as H

# 28 unused file indices, eight shards, 8 quartets from each file.
NFILE = 28*8
NQ = 8
NROW = 4*NQ*NFILE
SIGNED = len(I.FAMILIES)*NROW
PUBLIC = 384*2+22*8
TOTAL = SIGNED+PUBLIC


def blocks():
    return [(i, d) for i in range(228, 256) for d in range(8)]


def order():
    return np.random.default_rng(26123523).permutation(TOTAL)


def audit():
    use = set(i for group in E.L.SPLIT for a, b in E.L.spans(group) for i in range(a, b))
    block = set(i for i, _ in blocks())
    assert not use.intersection(block) and len(use | block) == 1536
    seeds = [I.source(k, d, i) for k in I.FAMILIES for d in range(8) for i in range(1536)]
    assert len(seeds) == len(set(seeds))
    assert len(blocks()) == NFILE and len(set(order())) == TOTAL


def store(f, v):
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.exists():
        with f.open("xb") as stream:
            np.save(stream, v, allow_pickle=False)
    a = np.load(f, allow_pickle=False)
    if a.dtype != v.dtype or not np.array_equal(a, v):
        raise ValueError("existing matrix")
    return dict(file=H.checksum(f), array=I.tag(a))


def curate(home):
    audit()
    held = home/"curator26"
    dest = home/"deployment26"
    x = np.empty((2, SIGNED, 75), np.float32)
    y = np.empty((SIGNED, 160), np.float32)
    g = I.sites()
    cols = np.stack([I.arrays()[k] for k in H.MODES])
    labels = []
    z = 0
    for family in I.FAMILIES:
        for i, d in blocks():
            a = I.piece(home/"bank", family, d, i, g)
            labels.append((family, i, d, I.source(family, d, i), I.tag(a)))
            w = a[:NQ].reshape(4*NQ, -1)
            x[:, z:z+len(w)] = w[:, cols].transpose(1, 0, 2)
            y[z:z+len(w)] = w[:, -160:]
            z += len(w)
        print("verified", family, z, flush=True)
    assert z == SIGNED and np.array_equal(x[0, :, :16], x[1, :, :16])
    assert np.isfinite(x).all() and np.isfinite(y).all()
    tag = H.receipt(held/"sources.json", dict(rows=labels))
    proof = store(held/"truth.npy", y)
    arrays = {m: store(dest/(m+".npy"), x[h]) for h, m in enumerate(H.MODES)}
    record = dict(blocks=NFILE, count=SIGNED, source=tag, reference=proof, arrays=arrays)
    return H.receipt(dest/"locked.json", record)


def masked(folder, mode, pin, size):
    f = folder/"locked.json"
    if H.checksum(f) != pin:
        raise ValueError("wrong inputs")
    info = json.loads(f.read_bytes())
    p = folder/(mode+".npy")
    x = np.load(p, allow_pickle=False)
    assert x.shape == (size, 75) and x.dtype == np.float32 and info["count"] == size
    assert info["arrays"][mode] == dict(file=H.checksum(p), array=I.tag(x))
    assert np.isfinite(x).all()
    return x


def joint(home, mode, external, paired):
    a = masked(home/"external26", mode, external, PUBLIC)
    b = masked(home/"deployment26", mode, paired, SIGNED)
    return np.ascontiguousarray(np.concatenate([a, b])[order()])


def development(home, path):
    """Export small subsets of the study and design folds, not the challenges."""
    import zipfile, io
    # Only the same 75 measurements and training strips. Keep both
    # array choices for separate fits. No test targets or geometry.
    def rows(group, k, m):
        n = 32 if group == "study" else 4
        v = []
        for idx, (z, q) in enumerate(E.L.batches(home, group, k, m, True)):
            assert idx == q["slot"] and q["start"] == (0 if n == 32 else 224)
            assert q["end"] == q["start"]+n
            v.append(z.reshape(n, -1, 4, 235)[:, :24].reshape(-1, 4, 235))
            if idx == 7:
                break
        a = np.concatenate(v)
        assert a.shape == (n*8*24, 4, 235) and np.isfinite(a).all()
        return a
    with zipfile.ZipFile(path, "x", 8, compresslevel=2) as f:
        for group in ("study", "design"):
            for k in I.FAMILIES:
                for m in H.MODES:
                    a = rows(group, k, m)
                    buf = io.BytesIO()
                    np.save(buf, a, allow_pickle=False)
                    f.writestr(group+"_"+k+"_"+m+".npy", buf.getvalue())
                print(group, k, flush=True)
    assert zipfile.ZipFile(path).testzip() is None
    return H.checksum(path)
