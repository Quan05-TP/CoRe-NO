"""Fixed-update, early selection supplement. Never read the scoring labels."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import inputs, train, modes
from .inputs import sha

ARMS = ("full", "static", "gate", "shrink", "no_warp", "FNO", "ConvGRU")
STEPS = (16, 32, 64, 128, 256, 384, 512)


class Control(train.Learner):
    def __init__(self, arm, xy):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(arm if arm in ("static", "FNO", "ConvGRU") else "full", xy)
        self.arm = arm
        if arm == "gate":
            self.requires_grad_(False)
            self.op.trust.requires_grad_(True)
        if arm == "no_warp":
            self.op.adapt.requires_grad_(False)
            for p in self.op.adapt.parameters():
                p.zero_()

    def forward(self, x):
        if self.arm != "shrink":
            return super().forward(x)
        z, p = train.unpack(x)
        a = self.op.diagnostics(z, self.xy, p)
        g = a["gate"]
        mid = p.mean(1) + (a["modal"].mean(1) - p.mean(1)) * g[..., 0]
        half = 0.5 * (p[:, 1] - p[:, 0]) * (1 - g[..., 1])
        return torch.stack((mid - half, mid + half), 1)


def fit(arm, xy, x, y, v, w, seed):
    torch.manual_seed(seed)
    g = torch.Generator(device="cuda").manual_seed(104 + seed)
    m = Control(arm, xy).cuda()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.002, fused=True, weight_decay=.0005)
    ix = torch.arange(64, device="cuda")

    def step():
        loss = train.objective(m(x.index_select(0, ix)), y.index_select(0, ix))
        loss.backward()
        return loss

    start = time.monotonic()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        step()
    opt.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = step()
    best = float(train.objective(train.unpack(v)[1], w))
    hist = [best]
    selected = 0
    state = None
    for k in range(1, STEPS[-1] + 1):
        ix.copy_(torch.randint(384, (64,), generator=g, device="cuda"))
        graph.replay()
        opt.step()
        if k in STEPS:
            with torch.no_grad():
                metric = float(train.objective(m.eval()(v), w))
                m.train()
                if not np.isfinite([best, metric, float(loss)]).all():
                    raise FloatingPointError((arm, seed, k))
                hist.append(metric)
                if metric < best:
                    best, selected = metric, k
                    state = {a: b.clone() for a, b in m.state_dict().items()}
    info = dict(seconds=time.monotonic() - start, selected=selected, history=hist,
                trainable=sum(p.numel() for p in params))
    return m.eval(), state, info


def contracts(root):
    paths = [Path(__file__), Path(train.__file__), Path(modes.__file__), Path(inputs.__file__),
             Path(train.net.__file__), Path(__file__).with_name("EARLY.md")]
    data = ["source/manifest.json", "queries/manifest.json", "selection.json"]
    for t in inputs.FOLDS:
        data.append(f"layouts/{t}.json")
        data.extend(f"cache/{t}.{l}.npz" for l in train.MAIN)
    return {**{p.name: sha(p) for p in paths}, **{p: sha(root/p) for p in data}}


def cases():
    for layout in train.MAIN:
        for t in inputs.FOLDS:
            for seed in range(8):
                for arm in ARMS:
                    yield (t, layout, seed, arm)


def make_query(root, task, xy):
    q, mu, sd = inputs.normalize(inputs.query(root, task), xy)
    with inputs.layout(xy):
        prior = inputs.physical.predict(q)["SpectralProbe"]
    return torch.as_tensor(inputs.pack(q, xy, prior), device="cuda"), mu, sd


@torch.no_grad()
def predict(m, state, queries):
    out = {}
    for t, (q, mu, sd) in queries.items():
        out[t+"_last"] = m(q).cpu().numpy() * sd + mu
        out[t+"_prior"] = train.unpack(q)[1].cpu().numpy() * sd + mu
    if state is not None:
        m.load_state_dict(state)
    for t, (q, mu, sd) in queries.items():
        out[t] = m(q).cpu().numpy() * sd + mu if state is not None else out[t+"_prior"]
    if any(z.shape != (64, 2, 100) or not np.isfinite(z).all() for z in out.values()):
        raise ValueError("invalid predictions")
    return out


def run(root):
    dest = root/"early"
    dest.mkdir(exist_ok=True)
    lock = contracts(root)
    fp = dest/"protocol.json"
    if fp.exists() and json.loads(fp.read_bytes()) != lock:
        raise ValueError("changed protocol or data")
    fp.write_text(json.dumps(lock, sort_keys=True))
    files = {fp.name: sha(fp)}
    last = None
    for i, job in enumerate(cases(), 1):
        t, layout, seed, arm = job
        p = dest/(".".join(map(str, job))+".npz")
        r = p.with_suffix(".json")
        if not r.exists():
            if (t, layout) != last:
                with np.load(root/"cache"/f"{t}.{layout}.npz") as a:
                    xy = a["xy"]
                    arrays = [torch.as_tensor(a[k], device="cuda") for k in ("x","y","v","w")]
                if (list(map(len, arrays)) != [384,384,48,48]
                        or xy.tolist() != json.loads((root/"layouts"/(t+".json")).read_bytes())[layout]):
                    raise ValueError("cache")
                queries = {}
                last = (t, layout)
            m, state, info = fit(arm, xy, *arrays, seed)
            if not queries:
                queries = {task: make_query(root, task, xy) for task in inputs.TASKS
                           if inputs.fold(task) == t}
            inputs.save(p, **predict(m, state, queries))
            info.update(job=job, pin=sha(p), inputs=files[fp.name], gpu=torch.cuda.get_device_name())
            tmp = r.with_suffix(".part")
            tmp.write_text(json.dumps(info, allow_nan=False))
            tmp.replace(r)
            print(i, *job, info["selected"], round(info["seconds"], 3), flush=True)
        meta = json.loads(r.read_bytes())
        if (meta["job"] != list(job) or meta["inputs"] != files[fp.name] or meta["pin"] != sha(p)
                or meta["selected"] != (0, *STEPS)[np.argmin(meta["history"])]):
            raise ValueError(p)
        files[p.name], files[r.name] = meta["pin"], sha(r)
    if contracts(root) != lock or len(files) != 673:
        raise ValueError("inventory")
    seal = dest/"seal.json"
    seal.write_text(json.dumps(files, sort_keys=True))
    print("sealed", sha(seal), flush=True)


if __name__ == "__main__":
    train.setup(0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
