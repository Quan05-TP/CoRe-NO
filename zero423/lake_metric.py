"""Lake profile scoring with nested station, entity and weather-cell weights."""
from collections import defaultdict

import numpy as np


def _ids(values, n, label):
    a = np.asarray(values)
    if a.shape != (n,) or a.dtype.kind not in "SUifu":
        raise ValueError(f"expected one {label} identifier per profile")
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError(f"nonfinite {label} identifier")
    return a.astype(str)


def _collapse(rows):
    """Drop the last index, averaging each distinct child exactly once."""
    by = defaultdict(list)
    for key, value in rows:
        by[key[:-1]].append(value)
    return {key: np.mean(values, axis=0) for key, values in by.items()}


def lake_scores(losses, groups, stations, cells, scale):
    """Score [profiles, channels] standardized MSE after native-depth averaging.

    For each lake, average its profiles within each station group, then weight
    its stations equally. The primary MSE weights each lake equally. The
    sensitivity analysis repeats this hierarchy inside each weather cell and
    weights cells equally. A lake spanning cells contributes only its local
    profiles in each cell. This is a reweighting check, not a bootstrap CI.
    """
    losses = np.asarray(losses, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if (losses.ndim != 2 or not losses.size or not np.isfinite(losses).all()
            or np.any(losses < 0)):
        raise ValueError("expected finite nonnegative profile MSE [profiles, channels]")
    if (scale.shape != (losses.shape[1],) or not np.isfinite(scale).all()
            or np.any(scale <= 0)):
        raise ValueError("expected one positive scale per channel")
    n = len(losses)
    groups = _ids(groups, n, "lake")
    stations = _ids(stations, n, "station")
    cells = _ids(cells, n, "weather cell")
    profiles = range(n)
    sites = _collapse(zip(zip(groups, stations, profiles), losses))
    lakes = _collapse(sites.items())
    local_sites = _collapse(zip(zip(cells, groups, stations, profiles), losses))
    local_lakes = _collapse(local_sites.items())
    weather = _collapse(local_lakes.items())

    def metrics(values):
        mse = np.mean(list(values), axis=0)
        return dict(error=float(np.sqrt(mse.mean())),
                    physical_rmse=(np.sqrt(mse) * scale).tolist())

    return dict(**metrics(lakes.values()), groups=len(lakes),
                mse_by_group={key[0]: value.tolist() for key, value in lakes.items()},
                weather_cell_balanced=dict(**metrics(weather.values()), cells=len(weather)))
