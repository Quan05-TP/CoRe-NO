"""Existing H52 development subset only, with byte-for-byte receipts."""
from pathlib import Path
import random
import sys
import json
import numpy as np
from .geometry import ACTIVE, CROSS, PRIMARY
from .purchase import buy, extract

KEYS = ("Buoyant", "Inclusion", "Interface")


def subset(root):
    for name in KEYS:
        files = sorted((root / name).glob("*.json"))
        assert len(files) == dict(Buoyant=152, Inclusion=99, Interface=100)[name]
        random.Random(53115).shuffle(files)
        for f in files[:20]:
            yield name, f


def acquire(root, folder, workers=5):
    from concurrent.futures import ThreadPoolExecutor
    from observatory.h15.ranges import request, sha
    folder.mkdir(exist_ok=True, parents=True)

    def one(item):
        key, path = item
        r = json.loads(path.read_bytes())
        h = 128 if key == "Buoyant" else 256
        dtype = np.dtype("<f4" if h == 256 else "<f8")
        start = 46 if h == 256 else 27
        block = h*h*dtype.itemsize
        dst = folder / (key + path.stem + ".npz")
        data = request(r["url"], r["base"]+start*block, 7*block)[0]
        assert sha(data) == r["frames"]
        v = np.frombuffer(data, dtype).reshape(7, h, h).astype("f")
        if dst.exists():
            np.testing.assert_array_equal(np.load(dst, allow_pickle=False)["x"], v)
        else:
            np.savez_compressed(dst, x=v)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, subset(root)))


def examples(folder):
    from .source import INDEX
    import torch
    table = {}
    for key in KEYS:
        files = sorted(folder.glob(key+"*.npz"))
        assert len(files) == 20
        a = np.stack([np.load(path, allow_pickle=False)["x"] for path in files])
        dt = 2./101. if key != "Buoyant" else 84./55.
        side = a.shape[-1]
        for pitch in ((1, 3) if side == 128 else (1, 3, 6)):
            for layout in (CROSS,)+PRIMARY:
                x, y = [], []
                for i in (side//4, 3*side//4):
                    for j in (side//4, 3*side//4):
                        ctr = (side//2, side//2) if pitch > side//72 else (i, j)
                        if ctr[0] == side//2 and (i, j) != (side//4, side//4):
                            continue
                        for end in (5, 6, 7):
                            q, target = extract(a[:, :end], ctr, pitch, layout)
                            obs = buy(q, layout, 0, dt)[0].values
                            x.append(np.column_stack([obs, np.full(len(obs), INDEX[layout, 0]),
                                                      np.full(len(obs), dt)]))
                            y.append(target)
                features = torch.tensor(np.concatenate(x), dtype=torch.float32)
                table.setdefault(key, []).append((features, np.concatenate(y), pitch, layout))
    return table


def score(folder, paths, device="cuda"):
    from .pilot import build
    import torch
    torch.set_num_threads(1)
    batches = examples(folder)
    report = {}
    with torch.no_grad():
        for path in paths:
            model = build(path.stem.split("_")[0]).to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            out = {}
            for key, records in batches.items():
                yp = model(torch.cat([x for x, *_ in records]).to(device)).cpu().numpy()[:, 0]
                res = []
                for x, y, pitch, layout in records:
                    guess = yp[:len(x)].astype("d")
                    yp = yp[len(x):]
                    def size(z):
                        return float(np.sqrt(np.mean(z*z, axis=1)).sum())
                    def dc(z):
                        return z - z.mean(axis=1, keepdims=True)
                    err = y.astype("d") - guess
                    res.append([layout.gap if layout != CROSS else -1, pitch, size(err), size(y),
                                size(dc(err)), size(dc(y.astype("d")))])
                r = np.array(res)
                assert len(yp) == 0
                for tag, ok in [("all", r[:, 0] > 0), ("far", r[:, 0] == 14),
                                ("cross", r[:, 0] < 0), ("near", r[:, 0] == 4)]:
                    a, b, c, d = r[ok, 2:].sum(axis=0)
                    out[key+"/"+tag] = [a/b, c/d]
            report[path.stem] = out
            avg = [np.mean([out[k+"/"+tag] for k in KEYS], 0) for tag in ("all", "far")]
            print(path.stem, np.round(np.concatenate(avg), 5), flush=True)
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for s in sys.argv[2:]:
        directory = root / s
        res = score(root/"dev", sorted(directory.glob("*.pt")))
        (directory/"historical.json").write_text(json.dumps(res, indent=2, allow_nan=False))
