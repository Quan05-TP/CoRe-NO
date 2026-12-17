"""Training-only driver and response diagnostics. No validation data are used."""
from .hxldc_center import np, Path, json, argparse


def diagnostic(root):
    with np.load(root / 'LDC' / 'train.npz', allow_pickle=False) as a:
        x = a['x'][:, :, 2].astype(float)
        y = a['y'].astype(float)
        q = a['q']
    sites = np.linalg.norm(q-.5, axis=1) < .29
    near = y[:, sites].mean(1)
    end = x[:, -1]
    change = end - x[:, -1-int(round(x.shape[1]/6))]
    feat = np.column_stack([np.ones_like(end), end, end**2, change, change**2, change*end])
    result = dict(near_sites=int(sites.sum()), objects=len(end))
    for k in (3, 6):
        d = feat[:, :k]
        residual = near - d @ np.linalg.lstsq(d, near, rcond=None)[0]
        result['relative_residual_'+str(k)] = (residual.std(0)/near.std(0)).tolist()
    dominance = []
    for field in np.moveaxis(y, 2, 0):
        sv = np.linalg.svd(field-field.mean(0), compute_uv=False)**2
        dominance.append(sv[0]/sv.sum())
    result['first_mode_energy'] = dominance
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    values = diagnostic(a.root)
    (a.out/'diagnostic.json').write_text(json.dumps(values, indent=2))
    print(values)
