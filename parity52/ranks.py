"""Descriptive ranks for H50--52. Re-select both comparators on every draw."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

STUDIES = {50: "interior50", 51: "chrono51", 52: "parity52"}


def pools(s, stage):
    yield "same", s.POOLS["same"]
    yield "variants", s.POOLS["variants"]
    if stage == 52:
        yield "h50", s.POOLS["h50"]
        yield "size", s.POOLS["size"]
        # Post hoc comparison without six targeted changes to Lift itself.
        neutral = s.POOLS["h50"] + s.POOLS["size"]
        assert len(set(neutral)) == 37
        assert set(neutral).isdisjoint(s.POOLS["intervention"])
        assert set(neutral) | set(s.POOLS["intervention"]) == set(s.POOLS["same"])
        yield "originalPlusSize", neutral


def compare(s, z, candidate, indices):
    assert candidate not in indices and len(set(indices)) == len(indices) >= 2
    main, rivals = z[:, candidate], z[:, indices]
    assert np.isfinite(main).all() and np.isfinite(rivals).all()
    order = np.argsort(rivals[0], kind="stable")
    top = np.sort(rivals, axis=1)
    result = dict(method=s.IDS[candidate][1], risk=main[0], rivals=len(indices),
                  rank=1 + int((rivals[0] < main[0]).sum()),
                  beaten=int((rivals[0] > main[0]).sum()),
                  tied=int((rivals[0] == main[0]).sum()),
                  medianGain=s.gain(main, np.median(top, axis=1))["gain"])
    for j, key in enumerate(("best", "second")):
        result[key] = s.IDS[indices[order[j]]][1]
        values = s.gain(main, top[:, j])
        for metric in ("ref", "gain", "wins", "lo", "hi", "passClock"):
            result[key + metric[0].upper() + metric[1:]] = values[metric]
    return result


def summarize(stage, home, root):
    s = import_module(STUDIES[stage] + ".analysis")
    rows = []
    for key in (s.F.HELD if stage == 52 else s.F.COUNTS):
        receipt = s.A.R.read(root / key / "manifest.json")
        meta, data = s.A.receive(home / f"Summary{stage}{key}.zip", receipt["digest"])
        assert key == meta["record"]["archive"]["archive"]
        assert meta["commitment"] == receipt["commitment"]
        study = s.Study(key, meta["index"], data)
        for c, clock in enumerate(s.G.CLOCKS):
            for h in range(3):
                v = data["cost"][c, :, :, h].reshape(8, len(s.IDS), -1)
                for panel, n, a, b in zip(study.panel, study.mult, study.starts, study.starts[1:]):
                    z = s.paired(v[:, :, a:b], study.seeds, study.draws.get(n))
                    info = dict(archive=key, panel=panel, units=n, clock=clock, delay=h)
                    for pool, index in pools(s, stage):
                        rows.append(dict(**info, pool=pool, **compare(s, z, s.I, index)))
                    if stage == 51:
                        # Secondary investigation, not a replacement for Chrono.
                        lift = s.IDS.index(("Cross", "Lift"))
                        index = [j for j in s.POOLS["same"] if j != lift] + [s.I]
                        rows.append(dict(**info, pool="refitLift", **compare(s, z, lift, index)))
    s.write(root, "ranking", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path, help="Folder of verified evidence archives")
    parser.add_argument("studies", type=int, nargs="+", choices=tuple(STUDIES))
    args = parser.parse_args()
    with threadpool_limits(1):
        for stage in args.studies:
            rows = summarize(stage, args.home, Path(STUDIES[stage]) / "report")
            print(stage, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
