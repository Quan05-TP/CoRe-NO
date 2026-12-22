"""Synthetic design audit. No target data, weights or device use."""
import os
if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
import numpy as np
from observatory import design
from . import policy, stress


def basis(seed, n=512, speed=stress.SPEED):
    """Rows 0:1500 are station-major five-frame blocks, last 16 are changes."""
    k, phase = stress.modes(np.random.default_rng(seed), (n,))
    omega = speed*np.linalg.norm(k, axis=1)
    z = np.cos((design.SITES@k.T+phase)[:, None] - np.arange(5)[None,:,None]*omega)
    x = policy.CENTER@k.T+phase
    return np.vstack([z.reshape(-1, n), np.cos(x-6*omega)-np.cos(x-5*omega)])


def blocks(ids):
    return (5*np.asarray(ids)[:,None]+np.arange(5)).ravel()


def ids(xy):
    index = {tuple(s): i for i, s in enumerate(design.SITES)}
    return [index[tuple(s)] for s in xy]


def hidden(seed, union, rank=1):
    """RMS .6 perturbations. Same leading direction as stress.hidden up to sign."""
    a = basis(seed)
    _, s, vh = np.linalg.svd(a[blocks(union)], full_matrices=True)
    if s[-1] < 1.e-9:
        raise ValueError("rank deficient probe")
    null = vh[len(s):].T
    _, sv, v = np.linalg.svd(a[-16:]@null, full_matrices=False)
    h = a@(null@v[:rank].T)*(2.4/sv[:rank])
    if abs(h[blocks(union)]).max() > 1.e-9:
        raise ValueError("invisible wave failed")
    h[blocks(union)] = 0.
    return h


def pick(f, pilot, sigma):
    """Greedy decrease of expected 16-dimensional squared error."""
    f = f.copy()
    x = f[:-16].reshape(300, 5, -1)
    t = f[-16:]
    fixed = blocks(pilot)
    # Keep a low-rank factor of the conditional covariance. Each update
    # right-multiplies by the square root via a rank-five correction.
    def update(a):
        _, s, v = np.linalg.svd(a, full_matrices=False)
        f[:] -= ((f@v.T)*(1.-sigma/np.hypot(sigma, s)))@v
    update(f[fixed])
    chosen = list(pilot)
    for _ in range(5):
        c = x@t.T
        risk = policy._gain(x@x.transpose(0,2,1)+sigma**2*np.eye(5), c)
        j = design._argbest(risk, chosen)
        chosen.append(j)
        update(x[j])
    return chosen


def reader(f, layout, sigma):
    x = f[blocks(layout)]
    return np.linalg.solve(x@x.T+sigma**2*np.eye(75), x@f[-16:].T).T


def evaluate(f, layouts, test, background, sigma):
    """Report pooled risks integrated exactly over signs and Gaussian noise."""
    rows = []
    for layout in layouts:
        op = reader(f, layout, sigma)
        index = blocks(layout)
        noise = sigma**2*np.sum(op**2)/16.
        clean = np.mean((op@background[index]-background[-16:])**2)+noise
        reading = test[index]
        gap = np.sqrt(np.mean(reading[-25:]**2,axis=0))
        residual = np.mean((op@reading-test[-16:])**2)
        rows.append([np.mean(gap), np.sqrt(clean), np.sqrt(residual), np.sqrt(clean+residual)])
    return np.array(rows)


def run():
    p = policy.Policy(np.zeros(6))
    pilot = ids(p.first)
    union = ids(np.unique(p.layouts.reshape(-1,2),axis=0))
    # Each hidden column is a possible perturbation of either sign.
    h = np.hstack([hidden(i,union,4) for i in range(23000,23016)])
    nominal = basis(23016,1024)*np.sqrt(2./1024)
    prior = np.hstack((nominal,h/np.sqrt(h.shape[1])))
    choices = np.setdiff1d(np.arange(300),pilot)
    rng = np.random.default_rng(23017)
    designs = {"Geometry":[pilot+ids(p.extra[0])],
               "Random":[pilot+rng.choice(choices,5,replace=False).tolist() for _ in range(128)],
               "Base":[pick(nominal,pilot,.05)],
               "Joint":[pick(prior,pilot,.05)]}
    for name in ("Base","Joint"):
        print(name, design.SITES[designs[name][0][10:]].tolist())
    x,y = stress.waves(23018,192)
    bg = np.vstack([x[:,:,design.SITES[:,0],design.SITES[:,1]].transpose(2,1,0).reshape(1500,-1),
                    design._center(y,len(y)).T])
    # Generate held-out perturbations only once every design has been chosen.
    test = np.hstack([hidden(i,union) for i in range(24000,24032)])
    print("sigma policy  gap clean hidden paired   paired_p10 p90")
    for sigma in (0.,.05,.2):
        for name, layouts in designs.items():
            v = evaluate(prior,layouts,test,bg,sigma)
            print(sigma,name, *np.round(v.mean(0),5), *np.round(np.quantile(v[:,-1],[.1,.9]),5))
    original = hidden(379,union)
    for name, layouts in designs.items():
        print("379",name,*np.round(evaluate(prior,layouts,original,bg,.05).mean(0),5))
    augmented = sorted(set(union+designs["Joint"][0]))
    worst = hidden(25000,augmented)
    print("new ambiguity, sites",len(augmented))
    for name in ("Base","Joint"):
        print("25000",name,*np.round(evaluate(prior,designs[name],worst,bg,.05).mean(0),5))


if __name__ == "__main__":
    run()
