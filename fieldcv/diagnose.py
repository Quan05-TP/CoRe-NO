"""Diagnose a frozen Response transfer checkpoint on the HX validation split.

From the source root run python -m fieldcv.diagnose --root DATA --run FAIR5
--out NEW.json. Add --device cuda:0 for CUDA or --accurate to compute driver
means and standard deviations in FP64 before the original regression solve.
Only diagnostic summaries depend on validation fields. Never fit a gate to
the in-sample alpha_star.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from atlas import episodes
from response import batch, fit, model
from response.run import digest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(run, device, row_id=None):
    lock = read(run / "validation-lock.json")
    study = run / "study.json"
    if not (run / "finished.json").is_file() or digest(study) != lock["lock"]:
        raise ValueError("Incomplete or changed validation study")
    rows = [r for r in read(study)["spec"]["rows"]
            if r["track"] == "transfer" and r["model"] == "Response"
            and r["targets"] == ["HX"] and "HX" not in r["domains"]
            and (row_id is None or r["id"] == row_id)]
    if len(rows) != 1:
        raise ValueError("Expected one HX transfer row. Specify --row for multiple seeds.")
    row = rows[0]
    key = row["id"]
    if Path(key).name != key:
        raise ValueError("Invalid row ID")
    path = run / "weights" / (key + ".pt")
    sha = digest(path)
    if sha != lock["weights"][key]:
        raise ValueError("Changed checkpoint")
    net = fit.build_model(row, None, "cpu")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return row, net.to(device).eval(), sha


def drivers(d, accurate):
    # Promote before reduction, keeping neural features and spatial labels
    # at the original precision. Explicitly ignore padding even if it is NaN.
    mask = d["xm"].bool()
    if not mask.any(1).all():
        raise ValueError("No known drivers")
    x = d["x"].masked_fill(~mask[..., None], 0)
    return dict(d, x=x.double() if accurate else x, xm=mask)


def moments(d):
    x = d["x"]
    w = d["xm"][..., None].to(x)
    n = w.sum(1).clamp_min(1)
    mean = (x * w).sum(1) / n
    std = (((x - mean[:, None]) * w).square().sum(1) / n).sqrt()
    return torch.cat((mean, std), 1).double()


def predict(net, b, accurate):
    """Decompose the neural proposal before observing query fields."""
    state, refs = net._base(b), net._references(b)
    prior, key, _ = net._predict(b, b["sy"], state)
    info = {}
    if refs is None:
        mix = 1.
        base = torch.zeros_like(prior)
        raw = prior
        prior_dir = prior
    else:
        sb, ref, res = refs
        support = drivers(sb, accurate)
        x = moments(support)
        scale = x.std(0, unbiased=False)
        info = dict(x_std=scale.tolist(),
                    live=(scale > 1.e-5 * (1 + x.mean(0).abs())).tolist())
        physical, mix = model.driver_weights(drivers(b, accurate), support, True)
        # The original operator uses a single-precision interpolation kernel.
        physical, mix = physical.to(prior), mix.to(prior)
        learned = model.paired_weights(key, ref)
        gate = net.pair_gate.sigmoid()

        def move(weights, field):
            return model.pair_residual(weights, b["q"], sb["q"], sb["w"], field)

        base = move(physical, b["support"][1])
        raw = prior + move((1 - gate) * physical + gate * learned, res)
        prior_dir = prior + move(physical, res) - base
    key_dir = raw - base - prior_dir
    mixed = base + mix * (raw - base)
    if not accurate:
        torch.testing.assert_close(mixed, net._condition(b, state, refs)["mean"])
    values = dict(base=base, raw=raw, mixed=mixed, prior=prior,
                  prior_dir=prior_dir, key_dir=key_dir,
                  no_key_mix=base + mix * prior_dir, no_prior_mix=base + mix * key_dir)
    return values, float(mix), info


def stats(d, span):
    mix = d["mix"]

    def get(v):
        return d[v][..., span]

    def obj(a, b):
        return (a * b * d["w"][..., None]).sum(1).mean(-1)

    def rms(a):
        return obj(a, a).sqrt()

    residual = get("y") - get("base")
    jump = get("raw") - get("base")
    norm = obj(jump, jump).mean()
    error = obj(residual, residual).mean()
    projected = obj(jump, residual)
    proj = projected.mean()
    best = proj / norm if norm > 0 else None
    ratio = (norm / error).sqrt().item() if error > 0 else None
    fields = ("base", "mixed", "raw", "prior", "no_key_mix", "no_prior_mix")
    errors = {k: rms(get(k) - get("y")) for k in fields}
    summary = {k: e.mean().item() for k, e in errors.items()}

    def relative(k):
        return (obj(get(k), get(k)).mean() / norm).sqrt().item() if norm > 0 else None

    summary.update(
        base_mse=error.item(), dir_mse=norm.item(), projection=proj.item(),
        norm_ratio=ratio, mix_norm_ratio=ratio * mix if ratio is not None else None,
        cosine=(proj / (error * norm).sqrt()).item() if error * norm > 0 else None,
        alpha_star=best.item() if best is not None else None,
        alpha_star_pos=best.clamp(0., 1.).item() if best is not None else None,
        negative_or_zero_direction=int((projected <= 0).sum()),
        worse_mixed=int((errors["mixed"] > errors["base"]).sum()),
        worse_raw=int((errors["raw"] > errors["base"]).sum()),
        add_mse_alignment=(-2 * mix * proj).item(), add_mse_norm=(mix**2 * norm).item(),
        delta_mse_all=errors["mixed"].square().mean().item() - error.item(),
        prior_ratio=relative("prior_dir"), key_ratio=relative("key_dir"))
    return summary


@torch.inference_mode()
def diagnose(root, run, device="cpu", accurate=False, row_id=None):
    with torch.inference_mode(False):
        row, net, sha = checkpoint(run, device, row_id)
    data = episodes.Cases(root, "HX", "val")
    source = episodes.Cases(root, "HX", "train")
    # The full train standard deviations are used only for reporting.
    sd = torch.as_tensor(episodes.scales(source)[1], device=device)
    records = dict(moments="float64" if accurate else "float32", device=str(device),
                   tf32=torch.backends.cuda.matmul.allow_tf32, weights=sha, row=row["id"],
                   reporting_train_std=sd.tolist(), n=len(data), pair_gate=net.pair_gate.sigmoid().item(),
                   scope="HX validation only. alpha_star minimizes pooled MSE with validation "
                         "labels for diagnosis only. Predictions never use this value. "
                         "Report means of per-object spatially weighted RMSE.")
    for k in (0, 16, 64):
        chunks = []
        for j in range(0, len(data), 8):
            rows = [data[i] for i in range(j, min(j + 8, len(data)))]
            b, y, sy = batch.pack_frozen(rows, "HX", source, device, dict(row, support_count=k))
            pred, mix, info = predict(net, episodes.reveal(b, sy, episodes.uniform(sy)), accurate)
            if chunks and (info != fixed_info or mix != fixed_mix):
                raise ValueError("Support statistics changed within the HX validation panel")
            fixed_info, fixed_mix = info, mix
            scale = b["ystd"][:, None, :len(sd)] / sd
            values = {name: v[..., :len(sd)] * scale for name, v in dict(pred, y=y).items()}
            chunks.append(dict(values, w=b["w"].double()))
        d = {key: torch.cat([c[key] for c in chunks]) for key in chunks[0]}
        d["mix"] = fixed_mix
        results = dict(**fixed_info, mix=fixed_mix, overall=stats(d, slice(None)),
                       channels=[stats(d, [c]) for c in range(len(sd))])
        records[str(k)] = results
        print(k, fixed_mix, *(results["overall"][a] for a in
                               ("base", "mixed", "cosine", "alpha_star", "worse_mixed")), flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--row", help="ID of a Response HX transfer fit")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--accurate", "--fp64", action="store_true",
                        help="Promote driver moments before computing means and standard deviations")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out file")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = diagnose(args.root, args.run, args.device, args.accurate, args.row)
    content = json.dumps(result, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(content + "\n")


if __name__ == "__main__":
    main()
