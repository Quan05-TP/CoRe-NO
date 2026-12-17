"""Development study for an HX cross-section with partial exterior measurements.

The input is a common, complete, unlabeled query cloud. Channel ordering follows
the HX export [1,3,4,5]. The three vector slots are modeled as tangential,
normal and axial. These are empirical roles inferred on reused development
data. A slice does not observe the third derivative of a 3-D velocity.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key] = '1'

from .geometry_response_run import (np, op, paths, dataset, digest, reference, Path, perf_counter,
                                     argparse, fingerprint, pins, same_prior, json, PIN)
from .geometry_response_report import write
import threadpoolctl


SEEDS = tuple(range(86301,86333))
LAYOUTS = ('full','fixed','complement','random_fixed')
ARMS = ('transport','geometry','dual_fixed','dual_selected','dual_linear',
        'transport_fixed','transport_selected','transport_linear',
        'zero_source','no_stream','joint_stream','no_axial','no_inlet')
PRIMARY = ARMS[0]


def solenoidal(a,b,length,ridge=.04):
    """Map [normal, tangent] using a parity-symmetric Gaussian stream function."""
    def kernel(x,u):
        d = (x[:,None]-u)/length
        v,w = d.transpose(2,0,1)
        k = np.exp(-.5*(d*d).sum(-1))
        return np.block([[(1.-w*w)*k,v*w*k],[v*w*k,(1.-v*v)*k]])
    def symmetric(x):
        return kernel(x,a)+kernel(x,a*[1.,-1.])*np.repeat([1.,-1.],len(a))
    return np.linalg.solve(symmetric(a)+np.eye(2*len(a))*ridge,symmetric(b).T).T


def ridge_fields(s,z,method):
    """Primal realization of the independently audited dual PRESS control."""
    q,inv = np.unique(s['q'].reshape(-1,2),axis=0,return_inverse=True)
    q = q.astype(float)
    inv = inv.reshape(s['w'].shape)
    X,Z,info = op.memory_basis(s,z)
    if method=='linear':
        X,Z = X[:,:1+info['drivers']],Z[:,:1+info['drivers']]
    n = len(X)
    mask = np.zeros((n,len(q)),bool)
    y = np.zeros((n,len(q),4))
    mask[np.arange(n)[:,None],inv] = True
    y[np.arange(n)[:,None],inv] = s['y']
    mu = y.sum(0)/mask.sum(0)[:,None]
    laws = op.support_laws(s,q,inv,mu)
    penalty = [.001] if method=='fixed' else [.00001,.0001,.001,.01,.1,1.]
    losses = np.zeros((len(penalty),4))
    beta = np.zeros((len(penalty),len(q),X.shape[1],4))
    weights = np.exp(-np.minimum((np.linalg.norm(q-.5,axis=1)/.32)**6,25.))
    for rows in np.unique(mask.T,axis=0):
        j = np.flatnonzero((mask==rows[:,None]).all(0))
        F = X[rows]
        Y = y[rows][:,j]
        for k,l in enumerate(penalty):
            H = np.linalg.solve(F.T@F+l*np.eye(F.shape[1]),F.T)
            beta[k,j] = np.einsum('fn,njc->jfc',H,Y)
            M = np.eye(len(F))-F@H
            residual = np.einsum('mn,njc->mjc',M,Y)/np.diag(M)[:,None,None]
            losses[k] += (weights[j,None]*(residual**2).sum(0)).sum(0)
    coef = np.stack([beta[v,:,:,j] for j,v in enumerate(losses.argmin(0))],axis=2)
    return q,np.einsum('ni,sic->nsc',Z,coef,optimize=True),mu,laws


def evaluate(s,z,arm=PRIMARY):
    op.checked(s,z)
    if arm not in ARMS or s['y'].shape[-1]!=4 or len(s['x'])!=16:
        raise ValueError('require registered HX arm and sixteen references')
    if arm.startswith('dual_'):
        return same_prior(s,z,select=arm!='dual_fixed',linear=arm=='dual_linear')
    if arm.startswith('transport_'):
        q,f,mu,laws = ridge_fields(s,z,arm.split('_')[1])
    else:
        q,f,mu,laws,_ = op.response_fit(s,z)
    query = z['q'][0].astype(float)
    out,info = op.spatial_fit(s,q,f,mu,laws,query)
    geo = info['gap']
    if arm=='geometry' or geo is None:
        return out,dict(status='geometry' if arm=='geometry' else 'no_gap')
    a,b = op.coordinates(q,geo),op.coordinates(query,geo)
    lo,hi,r = geo['left'],geo['right'],geo['extent']
    use = laws['active'][:,1:].all(1)
    front = use & (a[:,0]<lo)
    rear = use & (a[:,0]>hi)
    details = dict(front=int(front.sum()),rear=int(rear.sum()))
    if front.sum()<4 or rear.sum()<3 or info['lengths'][1] is None:
        return out,dict(details,status='insufficient')
    w = hi-lo
    x = b[:,0]
    before = x<.5*(lo+hi)
    d = (lo-x).clip(0.)
    layer = np.tanh(d/w)
    a0,u,v = a[front],f[:,front],f[:,rear]
    # RMS tangential radius under a uniform cross-section in [-r,r].
    ell = r/np.sqrt(3.)
    length = max(ell,info['lengths'][1])
    # Hypothesis for a missing axial derivative, using the two streams'
    # mean axial contrast over one normalized diameter. No conservation
    # assertion is made after wall tapering or tangential relaxation.
    source = .5*(v[:,:,3].mean(1,keepdims=True)-u[:,:,3].mean(1,keepdims=True))
    if arm=='zero_source':
        source[:] = 0.
    if arm!='no_stream':
        vector = np.c_[u[:,:,2]-source*a0[:,0],u[:,:,1]]
        speed = vector@solenoidal(a0,b,length).T
        normal = (speed[:,:len(b)]+source*x)*layer
        out[:,before,2] = normal[:,before]
        if arm=='joint_stream':
            tangential = speed[:,len(b):]*np.tanh(3.*d/w)
            out[:,before,1] = tangential[:,before]
    even = op.mirror_map(a0,b,1,False,ell)
    # Transport the incident profile along the symmetry axis. Interpolate
    # only deviations from the incident envelope within each side.
    def profile(points):
        return np.exp(-.5*(points[:,1]/r)**2)
    correction = profile(b)-even@profile(a0)
    if arm!='no_axial':
        axial = u[:,:,3]@even.T + u[:,:,3].max(1,keepdims=True)*correction
        rear_map = op.mirror_map(a[rear],b,1,False,r)
        downstream = (v[:,:,3]@rear_map.T)*np.tanh(2.5*(x-hi).clip(0.)/w)
        out[:,:,3] = np.where(before,axial*layer,downstream)
    if arm!='no_inlet':
        jet = np.linalg.norm(mu[front,1:],axis=1).argmax()
        pressure = u[:,:,0]@even.T + u[:,jet,0,None]*correction
        blend = np.clip(-x/(.5*r),0.,1.)
        out[:,:,0] += blend*(pressure-out[:,:,0])
    if not np.isfinite(out).all():
        raise FloatingPointError('nonfinite transport')
    return out,dict(details,status='ok',length=float(length),mean_source=float(source.mean()))


def predict(s,z):
    return evaluate(s,z)[0]


def panel(train,seed,layout):
    if layout!='random_fixed':
        return reference(train,seed,layout)
    s = reference(train,seed,'full')
    n = s['w'].shape[1]
    ix = np.random.default_rng([seed,271]).permutation(n)[:n//2]
    for k in ('q','w','y'):
        s[k] = s[k][:,ix]
    s['w'] = s['w']/s['w'].sum(1,keepdims=True)
    return s


def compare(values):
    # Input axes are method, reference draw, object and metric.
    m,s,g,c = values.shape
    avg = values.mean((1,2))
    gen = np.random.default_rng(1493)
    boot = np.empty((10000,m,c))
    for j in range(0,10000,250):
        u = gen.multinomial(s,np.full(s,1./s),size=250)/s
        v = gen.multinomial(g,np.full(g,1./g),size=250)/g
        boot[j:j+250] = np.einsum('bs,msgc,bg->bmc',u,values,v,optimize=True)
    interval = np.percentile(100.*(1.-boot[:,:1]/boot),[2.5,97.5],axis=0)
    for i in range(1,m):
        for k in range(c):
            diff = values[i,:,:,k]-values[0,:,:,k]
            yield dict(control=ARMS[i],metric=['rmse','source1','source3','source4','source5'][k],
                       primary=avg[0,k],baseline=avg[i,k],gain_pct=100*(1-avg[0,k]/avg[i,k]),
                       lo=interval[0,i,k],hi=interval[1,i,k],panel_wins=int((diff.mean(1)>0).sum()),
                       object_wins=int((diff.mean(0)>0).sum()),worst_panel=float(diff.mean(1).min()))


def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    def plan():
        return dict(seeds=SEEDS,layouts=LAYOUTS,methods=ARMS,primary=PRIMARY,
                    task='HX',objects=154,sites=16,sensors=0,threads=1,bootstrap=10000,
                    scope='exploratory reuse of development objects and geometry',
                    design_pilot='first 16 reused development objects with seeds 84101 and 84102',
                    pins=dict(pins(),hx_transport=digest(Path(__file__))),
                    inputs=[digest(p) for p in paths(root,'HX')])
    config = plan()
    if config['pins']['geometry_response']!=PIN:
        raise ValueError('geometry changed')
    (out/'plan.json').write_text(json.dumps(config,indent=2))
    train,z,y,sd,objects = dataset(root,'HX')
    shape = len(LAYOUTS),len(ARMS),len(SEEDS)
    scores = np.full((*shape,len(y),5),np.nan)
    times = np.empty(shape)
    rows,pairs,models = [],[],[]
    with (out/'runs.jsonl').open('x') as log:
        for l,layout in enumerate(LAYOUTS):
            for i,seed in enumerate(SEEDS):
                s = panel(train,seed,layout)
                mask = fingerprint(np.unique(s['q'].reshape(-1,2),axis=0))
                for m in np.random.default_rng([seed,171]).permutation(len(ARMS)):
                    arm = ARMS[m]
                    t = perf_counter()
                    pred,diag = evaluate(s,z,arm)
                    times[l,m,i] = perf_counter()-t
                    e = np.mean(((pred-y)/sd)**2,axis=1)
                    item = np.sqrt(np.column_stack((e.mean(1),e)))
                    scores[l,m,i] = item
                    row = dict(layout=layout,model=arm,seed=seed,mask=mask,seconds=times[l,m,i],
                               status=diag.get('status','control'),rmse=item[:,0].mean())
                    rows.append(row)
                    log.write(json.dumps(dict(row,diagnostics=diag),allow_nan=False)+'\n')
                log.flush()
            print(layout,dict(zip(ARMS,scores[l,:,:,:,0].mean((1,2)).round(6))),flush=True)
            pairs.extend(dict(layout=layout,**row) for row in compare(scores[l]))
            for m,arm in enumerate(ARMS):
                metrics = scores[l,m].mean((0,1))
                models.append(dict(layout=layout,model=arm,wall_median=np.median(times[l,m]),
                                   wall_max=times[l,m].max(),rmse=metrics[0],source1=metrics[1],
                                   source3=metrics[2],source4=metrics[3],source5=metrics[4]))
    if not np.isfinite(scores).all() or config!=plan():
        raise ValueError('incomplete scores or changed inputs')
    write(out/'panels.csv',rows)
    write(out/'paired.csv',pairs)
    write(out/'models.csv',models)
    np.savez_compressed(out/'scores.npz',loss=scores,seconds=times,
                        groups=np.array([fingerprint(o) for o in objects]))
    (out/'complete.json').write_text(json.dumps({p.name:digest(p) for p in out.iterdir()},indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    with threadpoolctl.threadpool_limits(limits=1):
        run(a.root,a.out)
