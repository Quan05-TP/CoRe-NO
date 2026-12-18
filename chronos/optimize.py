"""Matched AdamW training and validation of the four temporal baselines.

Only the tensor gather, forward and backward passes are captured. AdamW
remains eager so a replay can use a new scalar learning rate even on
older builds of fused AdamW. Warm-up uses the first three actual updates.
"""
from contextlib import nullcontext
import math
import warnings

import torch

from . import neural


def _check(x, y, vx, vy, steps, batch):
    if type(steps) is not int or steps < 8 or type(batch) is not int or batch < 1:
        raise ValueError("at least eight updates and a positive batch required")
    if any(v.dtype != torch.float32 or v.device != x.device or v.requires_grad
           for v in (x, y, vx, vy)):
        raise ValueError("use detached float32 inputs and targets on one device")
    if (x.ndim != 4 or x.shape[1] not in (1, 3) or x.shape[-2:] != (20, 20)
            or vx.shape[1:] != x.shape[1:] or not len(x) or not len(vx)
            or y.shape != (len(x), 100) or vy.shape != (len(vx), 100)):
        raise ValueError("expected [N,T,20,20] fields and [N,100] labels")


def _schedule(steps):
    return {k*steps//8 for k in range(1, 9)}


def fit(arm, x, y, vx, vy, mask, seed, steps=1024, batch=64, skip=True, graph=True):
    """Return the best validation checkpoint and eight mean object RMSEs.

    The same seed yields the same training row sequence across arm choices.
    GPU inputs, outputs and checkpoint tensors stay on their original device.
    Set graph=False to force eager execution. CPU always uses the eager path.
    """
    _check(x, y, vx, vy, steps, batch)
    gpu = x.is_cuda
    capture = bool(graph and gpu)
    with torch.cuda.device(x.device) if gpu else nullcontext():
        torch.manual_seed(seed)
        rng = torch.Generator(device=x.device).manual_seed(seed+104)
        model = neural.build(arm, x.size(1), mask, skip=skip).to(x.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002,
                                      weight_decay=.0005, fused=True if gpu else None)
        draws = torch.randint(len(x), (steps, batch), device=x.device, generator=rng)
        stream = None
        if capture:
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream) if capture else nullcontext():
            history = _run(model, optimizer, x, y, vx, vy, draws, stream)
        if stream is not None:
            torch.cuda.current_stream().wait_stream(stream)
        return model.eval(), history


def _run(model, optimizer, x, y, vx, vy, draws, stream):
    def backward(ids):
        pred = model(x.index_select(0, ids))
        error = (pred-y.index_select(0, ids)).square().mean(1)
        (error+1.e-5).sqrt().mean().backward()

    history = []
    best = None
    best_value = math.inf
    steps = len(draws)
    checkpoints = _schedule(steps)
    graph = None
    for i in range(steps):
        if i % 32 == 0:
            optimizer.param_groups[0]["lr"] = .00005+.000975*(1.+math.cos(math.pi*i/steps))
        if i == 3 and stream is not None:
            ids = draws[i].clone()
            graph = torch.cuda.CUDAGraph()
            optimizer.zero_grad(set_to_none=True)
            try:
                with torch.cuda.graph(graph, stream=stream):
                    backward(ids)
            except RuntimeError as exc:
                # No optimizer update is captured. An unsupported capture
                # can use the same fourth draw and remaining steps eagerly.
                graph = None
                warnings.warn("CUDA graph capture failed, continuing eagerly: "+str(exc),
                              RuntimeWarning, stacklevel=2)
        if graph is None:
            optimizer.zero_grad(set_to_none=True)
            backward(draws[i])
        else:
            # Capture recorded fresh gradients with grad=None. The graph
            # overwrites the same grad storage on each subsequent replay.
            ids.copy_(draws[i])
            graph.replay()
        optimizer.step()
        if i+1 in checkpoints:
            model.eval()
            with torch.no_grad():
                value = float((model(vx)-vy).square().mean(1).sqrt().mean())
            if not math.isfinite(value):
                raise FloatingPointError(f"nonfinite validation RMSE at step {i+1}")
            if value < best_value:
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_value = value
            history.append(value)
            model.train()
    optimizer.zero_grad(set_to_none=True)
    model.load_state_dict(best)
    return history
