"""Common simulations and already disclosed H27-H31 data only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from pulse38 import stream, development
from aperture32 import data as D


def prior(roots, dest, device="cuda"):
    torch.set_num_threads(1)
    *cal, ids, names = stream.calibration(roots, device=device)
    x = torch.cat([s[0] for s in cal])
    y = torch.cat([s[1] for s in cal])
    k = np.array(names)[ids.cpu().numpy()]
    assert len(names) == 68 and len(x) == 3 * 68 * 192
    values = dict(x=x.cpu().numpy(), y=y[:, D.I.CORE].cpu().numpy(),
                  k=np.tile(k, 3), fold=np.repeat(np.arange(3), len(k)))
    print("strata", *names, flush=True)
    with dest.open("xb") as f:
        np.savez(f, **values)
    print("prior", dest, sha256(dest.read_bytes()).hexdigest())


def history(released):
    x, y, k = development.load(released / "development.npz")
    assert len(x) == 12768
    labels = k.astype("U40")
    labels[np.flatnonzero(k == "H29Roll").reshape(-1, 4)[:, :2].ravel()] = "H29RollH"
    labels[labels == "H29Roll"] = "H29RollV"
    assert set(a[:3] for a in labels) == {"H27", "H28", "H29", "H30", "H31"}
    return x, y[:, D.I.CORE], labels


def load(path):
    with np.load(path, allow_pickle=False) as a:
        x, y, k, fold = [a[t] for t in ("x", "y", "k", "fold")]
    assert x.shape == (39168, 75) and y.shape == (39168, 16)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.array_equal(fold, np.repeat(np.arange(3), 13056))
    assert len(set(k)) == 68
    return x, y, k, fold
