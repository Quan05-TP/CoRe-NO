"""H52 development panels at the H53 set of spatial gauges."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from .geometry import TEST, PRIMARY, CROSS, CORE
from .dev import KEYS


def tracks(folder):
    sites = sorted({q for lay in TEST for q in lay.sites()} | set(CORE))
    data = {"sites": np.array(sites)}
    for key in KEYS:
        files = sorted(folder.glob(key+"*.npz"))
        assert len(files) == 20
        a = np.stack([np.load(path, allow_pickle=False)["x"] for path in files])
        side = a.shape[-1]
        for pitch in ((1, 3) if side == 128 else (1, 3, 6)):
            q, r = np.asarray(sites).T * pitch
            grid = (side//2,) if pitch > side//72 else (side//4, 3*side//4)
            data[key+str(pitch)] = np.stack([a[:, :, q+i, r+j] for i in grid for j in grid])
    return data


def examples(archive):
    import torch
    from .source import INDEX
    data = dict(np.load(archive, allow_pickle=False))
    loc = {tuple(p): i for i,p in enumerate(data.pop('sites'))}
    table = {}
    for k, w in data.items():
        name, pitch = k[:-1], int(k[-1])
        dt = 2./101. if name != "Buoyant" else 84./55.
        for layout in (CROSS,)+PRIMARY:
            e = [loc[layout.sites()[s]] for s in layout.ids()]
            y = np.diff(w[..., [loc[p] for p in CORE]], axis=-2)[..., -3:, :]
            x = np.stack([w[:, :, end+np.asarray(layout.times())][..., e]
                          for end in (4, 5, 6)], 1)
            y = y.transpose(0, 2, 1, 3).reshape(-1, 16)
            z = np.column_stack([x.reshape(-1, 75), np.full(len(y), INDEX[layout, 0]),
                                 np.full(len(y), dt)]).astype("f")
            table.setdefault(name, []).append((torch.from_numpy(z), y, pitch, layout))
    return table


def old_state(path, device):
    import torch
    return torch.load(path, map_location=device, weights_only=True)


def score(net, panel, cap=512):
    import torch
    def size(z):
        return np.linalg.norm(z, axis=1).sum()/4
    def center(z):
        return z - z.mean(axis=1, keepdims=True)
    result = {}
    net.eval()
    device = next(net.parameters()).device
    with torch.no_grad():
        for key, records in panel.items():
            X = torch.cat([x for x, *_ in records]).to(device)
            yp = torch.cat([net(t)[:, 0].cpu() for t in X.split(cap)]).numpy()
            res = []
            for x, y, pitch, layout in records:
                guess, yp = yp[:len(x)].astype("d"), yp[len(x):]
                err = y.astype("d") - guess
                res.append([layout.gap if layout != CROSS else -1, pitch, size(err), size(y),
                            size(center(err)), size(center(y.astype("d")))])
            r = np.array(res)
            assert len(yp) == 0
            for tag, ok in [("all", r[:, 0] > 0), ("far", r[:, 0] == 14),
                            ("mid", r[:, 0] == 8), ("cross", r[:, 0] < 0), ("near", r[:, 0] == 4)]:
                a, b, c, d = r[ok, 2:].sum(axis=0)
                result[key+"/"+tag] = [float(a/b), float(c/d)]
    return result


def run(dest, slot, path):
    import torch
    from .pilot import pilot, build
    from .source import SEEDS
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    seed = SEEDS[slot] - 10000
    panel = examples("old.npz")
    for _ in range(800):
        if "end "+str(slot) in (path/f"lane{slot}.log").read_text():
            break
        time.sleep(3)
    else:
        raise TimeoutError(slot)
    paths = sorted(path.glob(f"*_{seed}.pt"))
    assert paths, slot
    def inference(paths, tag):
        out = {}
        for p in paths:
            k = p.stem.split("_")[0]
            model = build(k).to("cuda")
            model.load_state_dict(old_state(p, "cuda"))
            out[k] = score(model, panel, 48 if k in ("FLRONet", "MaskedFNO") else 384)
            del model
        (dest/f"{tag}{slot}.json").write_text(json.dumps(out, allow_nan=False))
        print(tag, slot, len(out), flush=True)
    inference(paths, "pilot")
    for k in (["MaskedFNO", "FLRONet"] if slot%2==0 else ["FLRONet", "MaskedFNO"]):
        if not (dest/f"{k}_{seed}.pt").exists():
            pilot([k], dest, steps=2048, seed=seed, graph=True, n=1536, parts=64, batch=128)
        inference([dest/f"{k}_{seed}.pt"], k)
    print("end", slot, flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
