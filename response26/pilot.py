"""Small-sample development only. No allocation or choice on the closed panels."""
from pathlib import Path
import json, time, hashlib, gc
import torch
import numpy as np
from continuum25 import trial as T, practice as P, channels as C, intake as I, meter as M

# Use only exported training and design rows and the exposed H25 historical panel.
DEV = "83f09cb22057ed877daac907cc1406840a422e9906c30917da80381d3e6432af"
SCORES = ("Layer", "Gauss", "Plate", "Pulse", "PulseSign", "strata", "bumps",
          "plume", "strata1", "bumps1", "plume1", "plume2", "plume3")


def data(archive, history, mode, device):
    assert M.sha(archive) == DEV
    with np.load(archive, allow_pickle=False) as files:
        def rows(part):
            return [torch.as_tensor(files[f"{part}_{k}_{mode}"], device=device)
                    for k in I.FAMILIES]
        study, design = map(rows, ("study", "design"))
    for part, n in ((study,6144),(design,768)):
        assert all(g.shape == (n,4,235) and g.dtype == torch.float32 and
                   torch.isfinite(g).all() for g in part)
    with np.load(history, allow_pickle=False) as files:
        v = files["v"]
    assert I.tag(v) == P.DATA
    past = tuple(torch.as_tensor(np.ascontiguousarray(x), device=device)
                 for x in (v[:,I.arrays()[mode]], v[:,-16:]))
    dev = [(w.flatten(0,1)[:,:75], w.flatten(0,1)[:,75:]*40.) for w in design]
    return study, past, dev


@torch.no_grad()
def inspect(net, past, dev):
    net.eval()
    result = P.evaluate(net, past, dev)
    # Also score whether the value of the conditional correction transfers.
    if hasattr(net, "variants"):
        parts = (*dev, past)
        for i,(x,y) in enumerate(parts):
            y = y[:,net.core] if i < 3 else y*40.
            variants = {}
            for row in x.split(384):
                for label, z in net.variants(row).items():
                    variants.setdefault(label, []).append(z[:, net.core])
            for tag,values in variants.items():
                w = torch.cat(values)
                if i < 3:
                    name = I.FAMILIES[i]
                    u,v=map(C.contrast,(w,y))
                    result[tag+"_"+name] = float(P.reduce(w,y))
                    result[tag+"_"+name+"1"] = float(P.gain(u[:,1],v[:,1]))
                else:
                    cursor = 0
                    for case,n in zip(SCORES[:4],(128,128,840,1280)):
                        sl = slice(cursor,cursor+n)
                        result[tag+"_"+case] = float(P.reduce(w[sl],y[sl]))
                        cursor += n
                    def sign(t):
                        return t[1097::2]-t[1096::2]
                    result[tag+"_PulseSign"] = float(P.gain(sign(w),sign(y)))
    net.train()
    assert np.isfinite(list(result.values())).all()
    return result


def single(mode, arm, seed, study, past, dev, steps=4096, batch=24, scan=(1024,2048),
           device="cuda", lr=M.LR, stream=None, builder=None):
    cuda = device != "cpu"
    if cuda and stream is None:
        current = torch.cuda.current_stream()
        s = torch.cuda.Stream()
        s.wait_stream(current)
        with torch.cuda.stream(s):
            try:
                return single(mode,arm,seed,study,past,dev,steps,batch,scan,device,lr,s,builder)
            finally:
                current.wait_stream(s)
    assert steps >= 16
    torch.manual_seed(seed)
    if arm in T.NAMES:
        net, objective = T.create(mode, arm, study)
    elif builder is not None:
        net, objective = builder(mode, arm, study)
    else:
        raise ValueError(arm)
    net.to(device).train()
    adam = torch.optim.AdamW(net.parameters(), lr=lr, betas=(.9,.98), weight_decay=.013,
                              capturable=cuda, fused=cuda)
    ids = P.sampler(study, steps, batch, seed*7+6, device)
    index = torch.empty_like(ids[0])
    def update():
        adam.zero_grad(set_to_none=True)
        a = torch.cat([z.index_select(0,k) for z,k in zip(study,index.unbind())]).flatten(0,1)
        p,q = net(a[:,:75])
        e = objective(p,a[:,75:]*40.,q,net)
        e.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.8)
        adam.step()
        return e
    M.sync(device)
    start = time.monotonic()
    scores = []
    for i in range(steps):
        index.copy_(ids[i])
        if cuda and i == 12:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                val = update()
        if i < 12 or not cuda:
            val = update()
        else:
            graph.replay()
        if i+1 in scan or i+1 == steps:
            M.sync(device)
            dt = time.monotonic()-start
            loss = float(val)
            assert np.isfinite(loss) and float(next(iter(adam.state.values()))["step"]) == i+1
            result = inspect(net, past, dev)
            print(mode, arm, seed, i+1, round(dt,2), round(loss,3),
                  *[round(result[k],3) for k in SCORES], flush=True)
            scores.append(dict(steps=i+1, elapsed=dt, loss=loss, metrics=result))
    T.sanity(net,study)
    return dict(arm=arm, layout=mode, seed=seed, batch=batch, lr=lr,
                device=torch.cuda.get_device_name() if cuda else "cpu",
                parameters=sum(t.numel() for t in net.parameters()), trajectory=scores)


def screen(archive, history, path, arms, seeds=(329173,), layouts=T.MODES,
           device="cuda", builder=None, **opts):
    torch.set_num_threads(1)
    if device != "cpu":
        torch.cuda.set_per_process_memory_fraction(.42)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    path.mkdir(parents=True,exist_ok=True)
    print("score order", *SCORES, flush=True)
    for mode in layouts:
        args = data(archive, history, mode, device)
        for seed in seeds:
            for arm in arms:
                f = path / f"{mode}-{arm}-{seed}.json"
                if f.exists():
                    raise FileExistsError(f)
                result = single(mode,arm,seed,*args,device=device,builder=builder,**opts)
                P.publish(f, result)
                gc.collect()
        del args
        gc.collect()
