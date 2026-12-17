"""Independent post hoc candidate for thin point clouds. No locked source changes.

The detector only sees the coordinates supplied to it. Two dense parallel
faces bounding a sparse strip may indicate an insert, but the same pattern
can also be caused by a nonuniform sampling design in a continuous domain.
"""
import csv
from .geometry_response_run import (np, Path, argparse, json, digest, pins, dataset, PIN,
                                    TASKS, paths, op, score, reference, fingerprint)
from .geometry_response_cloud import PANELS, FRACTIONS, thin


NEW_CLOUDS = tuple(range(81501, 81517))
THRESHOLD = 10.


def face_pair(query, threshold=THRESHOLD):
    p = 2.*np.unique(query.astype(float),axis=0)-1.
    scores = []
    width = .05
    for j in (0,1):
        x, y = p[:,j], p[:,1-j]
        if len(np.unique(x))<.6*len(x) or np.ptp(y)<1.e-8:
            continue
        for frac in (.5,.625,.75,.875,1.):
            v = np.sort(x[np.abs(y)<=np.quantile(np.abs(y),frac)])
            gaps = np.diff(v)
            ids = np.flatnonzero((gaps>.035*np.ptp(x)) & (gaps<.25*np.ptp(x)))
            for k in ids:
                lo,hi = v[k:k+2]
                gap = hi-lo
                if not ((x<lo).any() and (x>hi).any()):
                    continue
                left = (x<=lo)&(x>=lo-width*gap)
                right = (x>=hi)&(x<=hi+width*gap)
                n1,n2 = left.sum(),right.sum()
                if min(n1,n2)<2:
                    continue
                spread = min(np.ptp(y[left]),np.ptp(y[right])) / np.ptp(y)
                if spread<.1:
                    continue
                interior = ((x>lo)&(x<hi)).sum()
                # Exclude the two forced endpoint observations from the
                # face count. This score is a heuristic, not a p-value.
                evidence = (n1+n2-2)*np.log1p(.5/width)-interior+np.log1p(spread)
                scores.append((float(evidence),j,lo,hi))
    if not scores or max(scores)[0] < threshold:
        return None
    evidence,j,lo,hi = max(scores)
    sign = 1. if lo+hi >= 0 else -1.
    left, right = sorted([sign*lo,sign*hi])
    return dict(axis=j,sign=sign,left=left,right=right,
                extent=float(np.abs(p[:,1-j]).max()),evidence=evidence)


def fallback(s,z,geo):
    """Reconstruct only the channels changed by the additional geometry."""
    op.checked(s,z)
    q, field, mu, laws, _ = op.response_fit(s,z)
    query = z['q'][0].astype(float)
    out, log = op.spatial_fit(s,q,field,mu,laws,query,geometry=False)
    if geo is None:
        return out
    first = np.asarray(log['first_order'])
    second = np.asarray(log['quadratic'])
    if not first.any() or not second.any():
        return out
    aa,bb = op.coordinates(q,geo),op.coordinates(query,geo)
    fluid = laws['active'][:,first].all(1)
    v = field[:,fluid][:,:,first]
    accepted = False
    for j in np.flatnonzero(second):
        target, info = op.head_mode(aa[fluid],bb,v,field[:,fluid,j],geo,
                                    check=(mu[fluid][:,first],mu[fluid,j]))
        if target is None:
            continue
        w = log['radial_weight'][j]
        out[:,:,j] = w*out[:,:,j]+(1.-w)*target
        accepted = True
    if not accepted:
        return out
    lo,hi = geo['left'],geo['right']
    distance = np.maximum(lo-bb[:,0],bb[:,0]-hi).clip(0.)
    front = bb[:,0]<=.5*(lo+hi)
    for j in np.flatnonzero(first):
        if log['radial_weight'][j]>0:
            continue
        axis = 1-geo['axis']
        odd = laws['reflection'][axis,j]<-.25
        use = laws['active'][:,j]
        if use.sum()<4:
            continue
        signed = (mu[:,j]>=0).all() or (mu[:,j]<=0).all()
        # Re-evaluate parity in the frame of the new slit.
        K = op.mirror_map(2.*q[use]-1.,2.*query-1.,axis,odd,log['lengths'][j])
        layer = np.tanh(np.where(front,3. if odd else 1.,2.5 if signed else 1.)*
                        distance/(hi-lo))
        out[:,:,j] = (field[:,use,j]@K.T)*layer
    return out


def predict(s,z):
    q = z['q'][0]
    if op.gap_evidence(q) is not None:
        return op.predict(s,z)
    return fallback(s,z,face_pair(q))


def run(root,out):
    out.mkdir(exist_ok=False)
    code = dict(pins(),geometry_response_sparse=digest(Path(__file__)),
                geometry_response_cloud=digest(Path(__file__).with_name('geometry_response_cloud.py')))
    data = [p for t in TASKS for p in paths(root,t)]
    hashes = [digest(p) for p in data]
    if code['geometry_response']!=PIN:
        raise ValueError('wrong predictor')
    plan = dict(tasks=TASKS,scope='post hoc new clouds on reused development data',
                coordinates=NEW_CLOUDS,seeds=PANELS,fractions=FRACTIONS,
                threshold=THRESHOLD, inputs=hashes, pins=code,
                uniform_clouds=128,sensors=0,references=16)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    result = []
    with (out/'rows.jsonl').open('x') as f:
        for task in TASKS:
            train,z,y,sd,g = dataset(root,task)
            full = {seed: op.predict(reference(train,seed,'full'),z) for seed in PANELS}
            for frac in FRACTIONS:
                additions, hits = 0, 0
                records = []
                for cloud in NEW_CLOUDS:
                    sub,idx = thin(z,frac,cloud)
                    prior = op.gap_evidence(sub['q'][0])
                    extra = face_pair(sub['q'][0]) if prior is None else None
                    additions += int(extra is not None)
                    hits += int(prior is not None)
                    for seed in PANELS:
                        s = reference(train,seed,'full')
                        original = op.predict(s,sub)
                        trial = original if extra is None else fallback(s,sub,extra)
                        target = y[:,idx]
                        a,b,c = [score(v,target,sd)['rmse'] for v in
                                 (full[seed][:,idx],original,trial)]
                        row = dict(task=task,layout='full',seed=seed,cloud=cloud,
                                   fraction=frac,points=len(idx),target=fingerprint(idx),
                                   prior=prior,addition=extra,dense=a,locked=b,candidate=c)
                        f.write(json.dumps(row,allow_nan=False)+'\n')
                        records.append([a,b,c])
                    f.flush()
                # Geometry-only negative control. No artificial field labels.
                count = len(idx)
                bad = 0
                for k in range(plan['uniform_clouds']):
                    null = np.random.default_rng([9655,k,count]).uniform(.28,.72,(count,2))
                    bad += int(op.gap_evidence(null) is None and face_pair(null) is not None)
                a,b,c = np.mean(records,0)
                result.append(dict(task=task,fraction=frac,points=count,detected=hits,
                                   additions=additions,uniform_false_positives=bad,
                                   dense=a,locked=b,candidate=c))
                print(task,frac,hits,additions,bad,round(b,5),round(c,5),flush=True)
    if code['geometry_response_sparse']!=digest(Path(__file__)) or PIN!=pins()['geometry_response']:
        raise ValueError('modified source')
    with (out/'scores.csv').open('x',newline='',encoding='utf-8') as f:
        table = csv.DictWriter(f,fieldnames=tuple(result[0]))
        table.writeheader()
        table.writerows(result)
    (out/'complete').write_text(digest(out/'rows.jsonl'))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.out)
