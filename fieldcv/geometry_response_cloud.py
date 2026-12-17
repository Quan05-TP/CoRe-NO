"""Post hoc resolution sensitivity on the same query nodes.

The dense-query run is evaluated only at the exact coordinates selected for
the thinner cloud. This isolates the information in the rest of the mesh.
"""
import csv
from .geometry_response_run import (np, Path, argparse, json, digest, pins, dataset, PIN,
                                    TASKS, SEEDS, paths, op, reference, score, fingerprint)


CLOUD_SEEDS = tuple(range(76301,76317))
FRACTIONS = (.75,.5,.375,.25,.125)
PANELS = SEEDS[:4]


def thin(z, fraction, seed):
    count = round(z['q'].shape[1]*fraction)
    idx = np.random.default_rng(seed).permutation(z['q'].shape[1])[:count]
    return dict(z, q=z['q'][:,idx], w=np.full((len(z['q']),len(idx)),1./count)), idx


def run(root,out):
    out.mkdir(exist_ok=False)
    code = dict(pins(),geometry_response_cloud=digest(Path(__file__)))
    inputs = [p for t in TASKS for p in paths(root,t)]
    hashes = [digest(p) for p in inputs]
    if code['geometry_response']!=PIN:
        raise ValueError('locked predictor mismatch')
    plan = dict(pins=code,hashes=hashes,scope='post hoc query coordinate thinning',
                tasks=TASKS,panels=PANELS,clouds=CLOUD_SEEDS,fractions=FRACTIONS,
                references=16,sensors=0,objects=154,layout='full',matched='same nodes and targets')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    tables = []
    with (out/'rows.jsonl').open('x') as f:
        for t in TASKS:
            train,z,y,sd,g = dataset(root,t)
            full = {}
            for seed in PANELS:
                s = reference(train,seed,'full')
                full[seed] = op.predict(s,z)
            for frac in FRACTIONS:
                rows = []
                for cloud in CLOUD_SEEDS:
                    sub, idx = thin(z,frac,cloud)
                    for seed in PANELS:
                        s = reference(train,seed,'full')
                        pred,info = op.evaluate(s,sub)
                        base = full[seed][:,idx]
                        labels = y[:,idx]
                        gap = info['gap']
                        r = dict(task=t,seed=seed,cloud=cloud,fraction=frac,points=len(idx),
                                 locations=fingerprint(idx),detected=bool(gap),geometry=gap,
                                 with_context=score(base,labels,sd)['rmse'],
                                 standalone=score(pred,labels,sd)['rmse'],
                                 delta=np.sqrt(np.mean(np.square((pred-base)/sd))))
                        f.write(json.dumps(r,allow_nan=False)+'\n')
                        rows.append(r)
                    f.flush()
                clouds = {r['cloud'] for r in rows if r['detected']}
                agg = dict(task=t,fraction=frac,points=len(idx),clouds=len(CLOUD_SEEDS),
                           detected=len(clouds),panels=len(PANELS),
                           with_context=np.mean([r['with_context'] for r in rows]),
                           standalone=np.mean([r['standalone'] for r in rows]),
                           delta=np.mean([r['delta'] for r in rows]))
                tables.append(agg)
                print(t,frac,agg['detected'],round(agg['standalone'],5),flush=True)
    if digest(Path(__file__))!=code['geometry_response_cloud'] or PIN!=pins()['geometry_response']:
        raise ValueError('source changed')
    with (out/'scores.csv').open('x',newline='',encoding='utf-8') as f:
        table=csv.DictWriter(f,fieldnames=tuple(tables[0]))
        table.writeheader()
        table.writerows(tables)
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    run(opt.root,opt.out)
