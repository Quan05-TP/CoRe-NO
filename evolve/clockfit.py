"""Fixed CUDA time control for two successive response fields.

One block consists of 16 sampled AdamW updates. Device events bracket the
draws, gathers, forward/backward passes and optimizer updates on one stream.
Initialization and warmup never update weights. Validation, checkpoint
copies and synchronization between blocks are outside the training budget.
CUDA elapsed time includes scheduling stalls and contention on the device.
This is a matched device-time control, not an equal-FLOP experiment.
"""
import math
from statistics import median
import time

import torch

from . import net


BLOCK = 16
CHECKS = 8


def _loss(pred, target):
    error = pred-target
    change = error[:, 1]-error[:, 0]
    level = (error.square().mean((1, 2))+1.e-5).sqrt()
    delta = (change.square().mean(1)+1.e-5).sqrt()
    return (level+.35*delta).mean()


def _rmse(pred, target):
    return (pred-target).square().mean((1, 2)).sqrt().mean()


def _check(arm, x, y, vx, vy, cap, batch):
    if arm not in net.ARMS or not math.isfinite(cap) or cap <= 0:
        raise ValueError("expected known arm and positive finite cap in seconds")
    if type(batch) is not int or batch < 1:
        raise ValueError("positive integer batch required")
    if not x.is_cuda or any(t.device != x.device or t.dtype != torch.float32 or t.requires_grad
                            for t in (x, y, vx, vy)):
        raise ValueError("expected detached FP32 data on one CUDA device")
    for a, b in ((x, y), (vx, vy)):
        if (a.ndim != 4 or a.shape[1:] != (5, 20, 20) or not len(a)
                or b.shape != (len(a), 2, 100)):
            raise ValueError("expected [N,5,20,20] observations and [N,2,100] responses")


def _rate(elapsed, cap):
    return .00005+.000975*(1.+math.cos(math.pi*elapsed/cap))


def _stop(times, elapsed, cap):
    # Only forecast the last checkpoint. No model loss enters this decision.
    return elapsed >= cap or (len(times) >= CHECKS and
                               elapsed+median(times[-5:]) > cap)


def _state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _train(arm, x, y, vx, vy, mask, seed, cap, batch, stream, wall):
    torch.manual_seed(seed)
    rng = torch.Generator(device=x.device).manual_seed(seed+104)
    model = net.build(arm, mask).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005, fused=True)
    ids = torch.zeros(batch, device=x.device, dtype=torch.long)
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)

    def backward():
        loss = _loss(model(x.index_select(0, ids)), y.index_select(0, ids))
        loss.backward()
        return loss

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        backward()
    optimizer.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        loss = backward()
    # Initialize the events and exercise replay before the timed updates.
    # Nothing has stepped the optimizer. Replay overwrites fresh gradients.
    start.record(stream)
    graph.replay()
    finish.record(stream)
    finish.synchronize()
    prep = time.perf_counter()-wall
    times, history, checks, rates = [], [], [], []
    elapsed = validation = discarded = 0.
    best = None
    best_value = math.inf
    best_step = 0

    def evaluate():
        nonlocal best, best_value, best_step, validation
        step = BLOCK*len(times)
        if not step or (checks and checks[-1]["step"] == step):
            raise RuntimeError("budget too small for eight distinct validation checkpoints")
        begin = time.perf_counter()
        model.eval()
        with torch.no_grad():
            value = float(_rmse(model(vx), vy))
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite validation at step {step}")
            if value < best_value:
                best, best_value, best_step = _state(model), value, step
        stream.synchronize()
        validation += time.perf_counter()-begin
        checks.append(dict(step=step, seconds=elapsed, rmse=value))
        history.append(value)
        model.train()

    while not _stop(times, elapsed, cap):
        # Protect the preceding legal checkpoint even if a block unexpectedly
        # stalls. An over-budget block is never validated or used for inference.
        previous = _state(model)
        rate = _rate(elapsed, cap)
        optimizer.param_groups[0]["lr"] = rate
        start.record(stream)
        draws = torch.randint(len(x), (BLOCK, batch), device=x.device, generator=rng)
        for draw in draws.unbind(0):
            ids.copy_(draw)
            graph.replay()
            optimizer.step()
        finish.record(stream)
        finish.synchronize()
        dt = start.elapsed_time(finish)*.001
        if not math.isfinite(dt) or dt <= 0:
            raise RuntimeError("invalid CUDA event duration")
        if elapsed+dt > cap:
            discarded = dt
            model.load_state_dict(previous)
            break
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite training loss")
        elapsed += dt
        rates.append(rate)
        times.append(dt)
        if len(history) < CHECKS-1 and elapsed >= cap*(len(history)+1)/CHECKS:
            evaluate()

    if len(history) != CHECKS-1:
        raise RuntimeError("budget too small for eight distinct validation checkpoints")
    evaluate()
    optimizer.zero_grad(set_to_none=True)
    model.load_state_dict(best)
    stream.synchronize()
    full = time.perf_counter()-wall
    info = dict(arm=arm, seed=int(seed), batch=batch, cap_seconds=cap, graph=True,
                device=torch.cuda.get_device_name(x.device), torch=str(torch.__version__),
                fp32=True, tf32=False, block_steps=BLOCK, steps=BLOCK*len(times),
                seconds=elapsed, budget_error_seconds=elapsed-cap,
                relative_error=(elapsed-cap)/cap, discarded_seconds=discarded,
                attempted_steps=BLOCK*(len(times)+int(discarded > 0)),
                attempted_seconds=elapsed+discarded, preparation_seconds=prep,
                validation_seconds=validation, wall_seconds=full,
                block_seconds=times, learning_rates=rates, checks=checks,
                best_step=best_step, best_rmse=best_value)
    return model.eval(), history, info


def fit(arm, x, y, vx, vy, mask, seed, cap=4., batch=64):
    """Return the best of eight checkpoints within a CUDA-event time cap.

    The same seed draws the same 16-batch blocks in each arm. The final
    accepted block must finish within cap. Attempted time additionally
    counts one possible rejected block, which cannot influence selection.
    Very short caps that preclude eight distinct checkpoints raise an error.
    """
    _check(arm, x, y, vx, vy, cap, batch)
    begin = time.perf_counter()
    with torch.cuda.device(x.device):
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        conv, matmul = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.cuda.stream(stream):
                return _train(arm, x, y, vx, vy, mask, seed, float(cap), batch, stream, begin)
        finally:
            torch.backends.cudnn.allow_tf32 = conv
            torch.backends.cuda.matmul.allow_tf32 = matmul
