"""Short development run. Never open held fields or use this as a confirmatory fit."""
import json
import sys
import time
from pathlib import Path
import torch
from .source import bank, draw, pack, ACTIVE, PRIMARY, CROSS
from .operator import Reach, METHODS
from .frames import split


def build(kind):
    from .wavelength import ARMS as SCALE,Wavelength
    if kind in SCALE:return Wavelength(kind)
    from .center import ARMS as FOCUS,build as focus
    if kind in FOCUS:return focus(kind)
    from .witness import NAMES as WITNESS,build as witness
    if kind in WITNESS:return witness(kind)
    if kind in METHODS:
        return Reach(kind)
    from .continuation import Bridge, NAMES
    if kind in NAMES:
        return Bridge(kind)
    from .flow import Flow, NAMES as FLOW
    if kind in FLOW:
        return Flow(kind)
    from .propagation import Path, NAMES as LAWS
    if kind in LAWS:
        return Path(kind)
    from .transport import Transport, NAMES as COHERENT
    if kind in COHERENT:
        return Transport(kind)
    from .recovery import Relay, NAMES as RELAYS
    if kind in RELAYS:
        return Relay(kind)
    from .recoverable import Resolve, TRIALS
    if kind in TRIALS:return Resolve(kind)
    from .auxiliary import Latent,READOUT
    if kind in READOUT:return Latent(kind)
    from .references import reference
    return reference(kind)


@torch.no_grad()
def metrics(net, batches):
    ans = []
    for x, y in batches:
        pred = torch.cat([net(t) for t in x.split(512)])[:, 0].double()
        target = y[:, 0].double()
        def rms(z):
            return z.square().mean(-1).sqrt().mean()
        def error(y, p):
            return (rms(y-p)/rms(y).clamp_min(1.e-12)).item()
        ans.append([round(error(target, pred), 6), round(error(split(target)[1], split(pred)[1]), 6)])
    return ans


def validation(device, n=96, stage=3):
    batches = []
    for l in [CROSS, *ACTIVE]:
        # Distances share field realizations and temporal increments.
        v = torch.cat([pack(l, *draw(l, n, k, stage*100000 + k*101, device)) for k in range(16)])
        batches.append((v[:, :77], v[:, 77:].reshape(-1, 3, 16)))
    return batches


def pilot(models, out, steps=2048, seed=531018, device="cuda", n=768, parts=64, batch=96, graph=False,
          source=None, lr=.00054, validation_set=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    pool = source if source is not None else torch.cat(
        [bank(slot, parts, n, device, stage=2) for slot in range(4)])
    val = validation_set if validation_set is not None else validation(device)
    draws = torch.randint(len(pool), (steps, batch),
                          generator=torch.Generator(device=device).manual_seed(seed), device=device)
    print("source", pool.shape, time.monotonic()-start, flush=True)
    for kind in models:
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{kind}_{seed}.json"
            if path.exists():
                raise FileExistsError(str(path))
        torch.manual_seed(seed)
        net = build(kind).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=device == "cuda", capturable=graph)
        t = time.monotonic()
        rows = []
        idx = torch.empty_like(draws[0])
        def step():
            opt.zero_grad(set_to_none=True)
            loss = net.loss(pool.index_select(0, idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
            return loss.detach()
        for i in range(steps):
            idx.copy_(draws[i])
            net.train()
            if graph and i >= 8:
                if i == 8:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        recorded = step()
                g.replay()
                loss = recorded
            else:
                loss = step()
            if i+1 in (128, 512, 1024, 2048, 4096, 8192, steps):
                if not torch.isfinite(loss):
                    raise ValueError(kind)
                net.eval()
                stats = metrics(net, val)
                avg = [round(sum(q[j] for q in stats[1:])/6, 6) for j in range(2)]
                rows.append(dict(step=i+1, train=float(loss), seconds=time.monotonic()-t,
                                 scores=stats, avg=avg))
                print(kind, i+1, round(time.monotonic()-t, 2), "mean", avg, "far", stats[-2:], flush=True)
        if out is not None:
            path.write_text(json.dumps(rows, indent=2, allow_nan=False))
            torch.save(net.state_dict(), path.with_suffix(".pt"))
        if graph and steps > 8:
            del g, recorded
        del net, opt
    print("finished", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    pilot(sys.argv[4:], Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), graph=True)
