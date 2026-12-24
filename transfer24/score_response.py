"""Curator for previously sealed intervention decisions. No model selection."""
from pathlib import Path
import csv,json,sys
import numpy as np
from . import seal_response as A, believe as J, contrasts as K
R,ARMS,Q,B = A.R,A.ARMS,A.Q,A.B
PRIMARY = ARMS.index("Front")


def verify(root,pin):
    base = root/"crossresponse"/"forecast"
    f = base/"seal.json"
    if R.digest(f)!=pin:
        raise ValueError("prediction lock")
    doc = json.loads(f.read_bytes())
    names = [f"{m}_{ch}.npz"for m in B.MODES for ch in R.STEP]
    if (doc["models"]!=list(ARMS) or doc["seeds"]!=list(R.SEEDS)
            or [name for name,_ in doc["forecasts"]]!=names or
            doc["reserve"]!=R.DIGESTS["reserve"]):
        raise ValueError("layout")
    for name,h in doc["forecasts"]:
        if R.digest(base/name)!=h:
            raise ValueError("predictions")
    A.receipts(root,doc["weights"])
    return base


def labels(root):
    D = R.D
    ledger = root/"intervene"/"reserve.json"
    if R.digest(ledger)!=R.DIGESTS["reserve"]:
        raise ValueError("cohort")
    y = []
    for j,(_,h,_,_)in zip(range(*D.SPLITS["reserve"]),json.loads(ledger.read_bytes())):
        if R.digest(D.location(root,j))!=h:
            raise ValueError("cohort changed")
        v = D.open_one(root,j)[0]
        t = D.INJECT+np.array(Q.LAGS)
        d = v[:,t+2,8:12,8:12]-v[:,t+1,8:12,8:12]
        y.append(d.reshape(2,2,2,16).transpose(2,0,1,3))
    y = np.array(y,dtype=float)
    if y.shape!=(256,2,2,2,16):
        raise ValueError("target")
    return y


def split(y):
    s = y[...,1,:]-y[...,0,:]
    m = s.mean(-2)
    d = s[...,0,:]-s[...,1,:]
    return np.concatenate([s,m[...,None,:],d[...,None,:]],-2)


def statistics(y,z):
    # [seed, block, lag, width, sign, cell]. Reduce in bounded pieces.
    k = len(y)
    z = z.reshape(-1,*y.shape).astype(float)
    truth = J.parts(y)
    response = J.parts(split(y))
    estimate = J.parts(split(z))
    error = J.parts(y-z)
    return dict(ordinary=J.L.rms(error).mean(-2),pooled=np.mean(error*error,axis=(-3,-1)),
                response=np.mean((estimate-response)**2,-1),
                power=np.mean(estimate**2,-1),cross=np.mean(estimate*response,-1))


def resample(rows,reps=10000):
    # Each of eight strata is a grid and an injection time. Keep both
    # signs, widths and lags and weight training seeds in pairs.
    n,s,k = rows[0].shape
    if k!=256 or s!=8 or n!=len(ARMS):
        raise ValueError("sampling design")
    rng = np.random.default_rng(7817118)
    strata = [np.arange(i,k,8)for i in range(8)]
    def skill(p):
        # Axes [...,metric,method]. Joint = harmonic-free sum of skills.
        f = p/p[...,:1].clip(1.e-24)
        f[...,1,:] = np.sqrt(f[...,1,:].clip(0.))
        t = 100.*(1.-f)
        return np.concatenate([t,t[...,1:2,:]+t[...,2:3,:]],-2)
    def summaries(p):
        z = skill(p)
        ours = z[...,PRIMARY]
        rival = np.delete(z,PRIMARY,axis=-1).max(-1)
        return np.stack([ours,ours-rival],-1)
    v = np.stack(rows)
    pieces = []
    for a in range(0,reps,128):
        b = min(reps-a,128)
        ws = rng.multinomial(s,np.full(s,1./s),size=b)/s
        w = np.zeros((b,k))
        for g in strata:
            w[:,g] = rng.multinomial(len(g),np.full(len(g),1./len(g)),size=b)/k
        p = (w@v.reshape(-1,k).T).reshape(b,len(rows),n,s)
        pieces.append(summaries(np.sum(p*ws[:,None,None],-1)))
    avg = v.mean((2,3))
    val = summaries(avg)
    points = skill(avg)
    wins = (summaries(v.mean(-1).transpose(2,0,1))>0.).sum(0)
    lo,hi = np.percentile(np.concatenate(pieces),[2.5,97.5],axis=0)
    out = []
    for j,name in enumerate(("ordinary","rms","response","interaction","common","joint")):
        other = points[j].copy()
        other[PRIMARY] = -np.inf
        alt = ARMS[other.argmax()]
        for h,base in enumerate(("Hold","Best")):
            out.append(dict(metric=name,against=base,rival=alt if h else "Hold",
                            gain=val[j,h],lo=lo[j,h],hi=hi[j,h],wins=int(wins[j,h])))
    return out

def analyze(tag,q):
    t = [q[key][...,0].mean((3,4))for key in ("ordinary","pooled")]
    r = q["response"][...,0]
    tests = resample([*t,r[...,:2].mean((3,4)),r[...,3].mean(3),r[...,2].mean(3)])
    rows = []
    for lag,idx in (("pool",slice(None)),("3",slice(0,1)),("7",slice(1,2))):
        def average(a):
            return a[:,:,:,idx].mean((1,2,3))
        for z in ("ordinary","pooled","response"):
            y = average(q[z])
            widths = ("broad","narrow","common","interaction") if z=="response" else ("broad","narrow")
            names = ("pool",*widths)
            def attach(a):
                return np.concatenate([a[:,:2].mean(1,keepdims=True),a],1)
            y = attach(y)
            gain = y/y[0].clip(1.e-24)
            if z=="pooled":
                gain = np.sqrt(gain.clip(0.))
            if z=="response":
                power = attach(average(q["power"]))
                dot = attach(average(q["cross"]))
                cosine = dot/np.sqrt(power*y[0]).clip(1.e-24)
                factor = power/y[0].clip(1.e-24)
            for i,arm in enumerate(ARMS):
                for j,w in enumerate(names):
                    for k,g in enumerate(J.GROUPS):
                        cells = dict(arm=arm,lag=lag,name=w,scale=g,metric=z,
                                     risk=y[i,j,k],gain=100.*(1.-gain[i,j,k]),
                                     power=factor[i,j,k] if z=="response"else "",
                                     cosine=cosine[i,j,k] if z=="response"else "")
                        rows.append(dict(**tag,**cells))
    return rows,[dict(**tag,**a)for a in tests]


def summarize(output,source,replay):
    rows,sig,cost = [],[],[]
    for m in B.MODES:
        for which in R.STEP:
            key = f"{m}_{which}"
            for kind in A.LATENCY:
                name = key+"_"+kind
                tag = dict(mode=m,budget=which,view=kind)
                with np.load(output/(name+".npz"),allow_pickle=False)as f:
                    values = {k:f[k]for k in f.files if k!="fees"}
                    fee = f["fees"]
                if kind=="orbit":
                    for i,a in enumerate(ARMS):
                        for j,b in enumerate(fee[i]):
                            cost.append(dict(mode=m,budget=which,arm=a,trial=j,chosen=int(b[0]),
                                    allowed=int(b[1]),cpu=b[2],total=b[3],inference=b[4]))
                y,s = analyze(tag,values)
                rows.extend(y)
                sig.extend(s)
                if kind=="orbit":
                    print(key,*(f"{a['metric']} {a['against']} {a['gain']:.3f} [{a['lo']:.3f},{a['hi']:.3f}] {a['rival']}"for a in s if a["metric"] in ("response","ordinary","joint")),flush=True)
                del values
    for key,tab in (("skill",rows),("test",sig),("cost",cost)):
        f = output/(key+".csv")
        if replay:
            with f.open(encoding="utf8")as stream:
                v = list(csv.DictReader(stream))
            if len(v)!=len(tab) or any(a!={k:str(d)for k,d in t.items()} for a,t in zip(v,tab)):
                raise ValueError("replay")
        else:
            K.table(f,tab)
    if replay:
        print("replayed",len(rows),len(sig),len(cost))


def measure(root,pin,output):
    base = verify(root,pin)
    y = labels(root)
    output.mkdir(parents=True,exist_ok=False)
    for m in B.MODES:
        for which in R.STEP:
            key = f"{m}_{which}"
            with np.load(base/(key+".npz"),allow_pickle=False) as z:
                p,cost = z["p"],z["cost"]
            if (p.shape!=(2,len(ARMS),8,2048,16) or np.any(p[:,0]) or
                    not np.isfinite(p).all() or cost.shape!=(len(ARMS),8,5)):
                raise ValueError("forecast array")
            for j,view in enumerate(A.LATENCY):
                v = [statistics(y,a) for a in p[j]]
                data = {k:np.stack([a[k]for a in v]) for k in v[0]}
                np.savez(output/(key+"_"+view+".npz"),**data,fees=cost)
                del v,data
            del p
    (output/"seal.json").write_bytes((base/"seal.json").read_bytes())
    summarize(output,pin,False)


if __name__=="__main__":
    if sys.argv[1]=="replay":
        summarize(Path(sys.argv[2]),None,True)
    else:
        measure(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
