"""Stratified pulse response analysis for the locked pair experiment."""
from pathlib import Path
from hashlib import sha256
import sys,csv,json
import numpy as np
from . import impulse as I, paired as P, believe as J
from . import resolution as R
B,C = P.B,P.C
ARMS = ("Hold",)+P.ARMS
GROUPS = J.GROUPS
CHECKS = ("step","timed")
LAGS = (0,*I.SHIFTS)


def read(root):
    bank = []
    cost = []
    for j in range(I.GROUPS):
        p = root/"impulses"/f"b{j:04d}.npz"
        with np.load(p,allow_pickle=False)as h:
            v = h["examples"]
            if (int(h["seed"])!=I.BASE+j*129073 or int(h["lag"])!=I.SHIFTS[j//2%2] or
                    int(h["cut"])!=(17,28,42,59)[j//4%4] or
                    tuple(h["grid"])!=((96,64,27) if j%2==0 else (120,80,34)) or
                    not np.array_equal(v,I.varying.extraction(h["frames"])) or
                    not np.array_equal(v[4,:124],v[5,:124]) or
                    np.array_equal(v[4,124:140],v[5,124:140])):
                raise ValueError("block")
            bank.append(v)
            cost.append([p.name,sha256(p.read_bytes()).hexdigest(),float(h["cpu"])])
    return np.array(bank),cost


def run(root,mode,which,index,data):
    n = len(data)
    x = np.ascontiguousarray(data.reshape(6*n,640)[:,B.geometry(mode)[1]])
    answers = [np.zeros((n,6,16))]
    bills = []
    for arm in P.ARMS:
        out = P.location(root,mode,index,arm)
        model,fee = P.load(out,mode,arm,P.SEEDS[index],which)
        pred = P.G.orbit(model,x).mean(1)[:,C].astype(float).reshape(n,6,16)
        if not np.isfinite(pred).all() or not np.array_equal(pred[:,4],pred[:,5]):
            raise ArithmeticError("identical inputs")
        answers.append(pred)
        bills.append([arm,sha256(out.read_bytes()).hexdigest(),*fee])
    return np.array(answers),bills


def statistics(y,z):
    # Predictions axes [method, seed, group, 6, 16]. The two
    # opposite perturbations remain together in every statistic.
    y = np.array(y,dtype=float).reshape(-1,3,2,16)
    z = np.array(z,dtype=float).reshape(len(ARMS),-1,*y.shape)
    x = J.parts(y)
    p = J.parts(z)
    target = x[...,1,:,:]-x[...,0,:,:]
    pred = p[...,1,:,:]-p[...,0,:,:]
    delta = pred-target
    ordinary = J.L.rms(x-p).mean(-2)
    response = np.mean(delta**2,-1)
    alignment = np.mean(pred*target,-1)
    power = np.mean(pred**2,-1)
    if np.max(power[:,:,:,2])!=0.:
        raise ArithmeticError("unidentifiable control")
    # The lower bound below is on ordinary MSE, checked before
    # any averaging over blocks or seeds.
    lower = .25*np.mean(target[:,2]**2,-1)
    risk = np.mean((x[:,2]-p[:,:,:,2])**2,(-3,-1))
    if np.any(risk<lower-1.e-14):
        raise ArithmeticError("bound")
    return dict(ordinary=ordinary,response=response,alignment=alignment,power=power,
                floor=lower,hidden=risk)


def average(r):
    target = r["response"][0]
    mean = lambda a:a.mean((1,2))
    total = mean(r["power"])
    dot = mean(r["alignment"])
    scale = target.mean((0,1))
    def skill(q):
        a = mean(q)
        return 100.*(1.-a/np.maximum(a[0],1.e-28))
    return dict(ordinary=skill(r["ordinary"]),contrast=skill(r["response"]),
                power=total/scale.clip(1.e-28),cosine=dot/np.sqrt(scale*total).clip(1.e-28))


def resample(q,strata,seed=108620,reps=10000):
    # q [reader, seed, block], reselect best competitor per bootstrap
    n,s,k = q.shape
    i = ARMS.index("Symmetric")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata==v)for v in np.unique(strata)]
    pieces = []
    for b in range(0,reps,256):
        t = min(256,reps-b)
        ws = rng.multinomial(s,np.full(s,1./s),size=t)/s
        w = np.empty((t,k))
        for g in groups:
            w[:,g] = rng.multinomial(len(g),np.full(len(g),1./len(g)),size=t)/k
        v = (w@q.reshape(-1,k).T).reshape(t,n,s)
        r = (v*ws[:,None]).sum(2)
        alt = np.delete(r,i,axis=1).min(1)
        pieces.append(100.*(alt-r[:,i])/r[:,0].clip(1.e-28))
    u = q.mean(2)
    other = np.delete(u,i,axis=0)
    point = 100.*(other.mean(1).min()-u[i].mean())/u[0].mean().clip(1.e-28)
    return dict(diff=point,wins=int(np.sum(u[i]<other.min(0))),
                low=np.quantile(np.concatenate(pieces),.025),high=np.quantile(np.concatenate(pieces),.975))


def analyze(mode,check,values,count):
    rows,sig = [],[]
    idx = np.arange(I.GROUPS)
    for lag in LAGS:
        ix = idx if not lag else idx[np.array(I.SHIFTS)[idx//2%2]==lag]
        z = {k:v[:,:,ix]if k!="floor"else v[ix]for k,v in values.items()}
        stat = average(z)
        for i,name in enumerate(I.NAMES):
            info = dict(mode=mode,check=check,lag=lag,name=name,seeds=count,groups=len(ix))
            for h,arm in enumerate(ARMS):
                for j,e in enumerate(GROUPS):
                    d = {k:v[h,i,j]for k,v in stat.items()}
                    if name=="Hidden":
                        d.update(lower=z["floor"][:,j].mean(),risk=z["hidden"][h,:,:,j].mean())
                    else:
                        d.update(lower="",risk="")
                    rows.append(dict(**info,arm=arm,scale=e,**d))
            if count==8:
                for target in ("ordinary","response"):
                    c = z[target][:,:,:,i,0]
                    sig.append(dict(**info,target=target,**resample(c,ix%16)))
            if not lag:
                print(mode,check,count,name,*(np.round(stat["contrast"][:,i,0],3)),flush=True)
    return rows,sig


def table(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(root,count,output):
    d,logs = read(root)
    y = d[:,:,124:140]
    rows,sigs = [],[]
    archives = {}
    charges = []
    for m in B.MODES:
        for which in CHECKS:
            trials = []
            for i in range(count):
                pred,price = run(root,m,which,i,d)
                charges.append([m,which,i,price])
                trials.append(pred)
            r = statistics(y,np.stack(trials,1))
            z,s = analyze(m,which,r,count)
            rows.extend(z)
            sigs.extend(s)
            for k,v in r.items():
                archives[m+"_"+which+"_"+k] = v
    if output is not None:
        if count!=8:
            raise ValueError("preliminary")
        output.mkdir(exist_ok=False,parents=True)
        table(output/"skill.csv",rows)
        table(output/"test.csv",sigs)
        np.savez_compressed(output/"pulse.npz",**archives)
        (output/"audit.json").write_bytes((json.dumps(
            dict(sim=logs,fit=charges),sort_keys=True,indent=1)+"\n").encode())


def replay(output):
    rows,sig = [],[]
    with np.load(output/"pulse.npz",allow_pickle=False)as h:
        for m in B.MODES:
            for which in CHECKS:
                keys = ("ordinary","response","alignment","power","floor","hidden")
                r = {k:h[m+"_"+which+"_"+k] for k in keys}
                if np.any(r["hidden"]<r["floor"][None,None]-1.e-14):
                    raise AssertionError("inconsistent bound")
                z,s = analyze(m,which,r,8)
                rows.extend(z)
                sig.extend(s)
    for k,r in (("skill",rows),("test",sig)):
        with (output/(k+".csv")).open(encoding="utf8")as f:
            values = list(csv.DictReader(f))
        if len(values)!=len(r) or any(u!={k:str(v) for k,v in a.items()}for u,a in zip(values,r)):
            raise AssertionError("replay")
    print("replay passed",len(rows),len(sig))


if __name__=="__main__":
    if sys.argv[1]=="replay":
        replay(Path(sys.argv[2]))
    else:
        report(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
