"""Forecast both arrays on sealed controlled interventions without responses."""
from pathlib import Path
from hashlib import sha256
import sys,json,time
import numpy as np
from . import response_trial as R
D,Q,B = R.D,R.Q,R.B
ARMS = ("Hold",)+R.ARMS
LATENCY = ("identity","orbit")


def query(root):
    f = root/"intervene"/"reserve.json"
    if R.digest(f)!=R.DIGESTS["reserve"]:
        raise ValueError("intervention pin")
    ledger = json.loads(f.read_bytes())
    a,b = D.SPLITS["reserve"]
    if len(ledger)!=b-a:
        raise ValueError("missing rows")
    output = {m:[]for m in B.MODES}
    for j,(name,h,_,pre)in enumerate(ledger):
        path = D.location(root,a+j)
        if name!=path.name or R.digest(path)!=h:
            raise ValueError("block")
        with np.load(path,allow_pickle=False)as z:
            # Simulation files contain complete histories. Export only
            # the registered measurements. Never form the target here.
            cube = z["frame"]
            for mode in B.MODES:
                x,y,t = Q.S.grid(mode)[:3]
                if (np.any(t>0)or np.any(t< -12) or
                    np.any((5<=x)&(x<15)&(5<=y)&(y<15))):
                    raise ValueError("measurement support")
                for lag in Q.LAGS:
                    p = np.ascontiguousarray(cube[:,D.INJECT+lag+t,x,y])
                    if p.shape!=(4,75) or not np.isfinite(p).all():
                        raise ValueError("measurement")
                    output[mode].append(p)
    out = {k:np.concatenate(v) for k,v in output.items()}
    if not np.array_equal(*(q[:,:16]for q in out.values())):
        raise ValueError("pilot")
    return out


def receipts(root,pin):
    f = root/"crossresponse"/"weights.json"
    if R.digest(f)!=pin:
        raise ValueError("weight inventory")
    rows = json.loads(f.read_bytes())
    files = {}
    if [tuple(v[:3])for v in rows]!=list(R.jobs()) or len(set(R.jobs()))!=224:
        raise ValueError("order")
    for m,j,arm,h,cost in rows:
        f = R.outfile(root,m,j,arm)
        if R.digest(f)!=h:
            raise ValueError("weights changed")
        files[m,j,arm] = (f,cost)
    return files


def forecast(root,pin):
    files = receipts(root,pin)
    inp = query(root)
    out = root/"crossresponse"/"forecast"
    out.mkdir(exist_ok=True,parents=True)
    ledger = []
    for m in B.MODES:
        obs = inp[m]
        # The reader receives permuted, unpaired rows, without lag keys.
        rng = np.random.default_rng(391158)
        ix = rng.permutation(len(obs))
        inverse = ix.argsort()
        x = np.ascontiguousarray(obs[ix])
        source = sha256(x.tobytes()).hexdigest()
        for step,which in enumerate(R.STEP):
            name = f"{m}_{which}.npz"
            base = out/name
            forecasts = np.zeros((len(LATENCY),len(ARMS),len(R.SEEDS),len(x),16),"f4")
            fees = np.zeros((len(ARMS),len(R.SEEDS),5),float)
            for j,arm in enumerate(ARMS[1:],1):
                for i,seed in enumerate(R.SEEDS):
                    f,cost = files[m,i,arm]
                    model,bill = R.load(f,m,arm,seed,which)
                    if list(bill)!=cost[step]:
                        raise ValueError("billing")
                    t = time.process_time()
                    p = np.concatenate([R.orbit(model,x[s:s+256]) for s in range(0,len(x),256)])
                    avg = p.mean(1)
                    elapsed = time.process_time()-t
                    if not np.isfinite(p).all() or not np.allclose(
                            p[:1],R.orbit(model,x[:1]),atol=2.e-6,rtol=1.e-5):
                        raise ArithmeticError("singleton")
                    forecasts[:,j,i] = np.stack([p[:,0],avg])[:,inverse]
                    fees[j,i] = [*bill,elapsed]
            if base.exists():
                with np.load(base,allow_pickle=False)as z:
                    if (str(z["source"])!=source or not np.array_equal(z["p"],forecasts)
                        or not np.array_equal(z["cost"][:,:,:4],fees[:,:,:4])):
                        raise ValueError("different predictions")
            else:
                part = base.with_suffix(".part.npz")
                np.savez(part,p=forecasts,cost=fees,source=source)
                part.replace(base)
            ledger.append([name,R.digest(base)])
            print("sealed",name,ledger[-1][1],flush=True)
    doc = dict(weights=pin,models=list(ARMS),seeds=list(R.SEEDS),forecasts=ledger,
               reserve=R.DIGESTS["reserve"])
    target = out/"seal.json"
    if target.exists() and json.loads(target.read_bytes())!=doc:
        raise ValueError("already sealed")
    target.write_bytes((json.dumps(doc,sort_keys=True,indent=1)+"\n").encode())
    print("receipt",R.digest(target))


if __name__=="__main__":
    forecast(Path(sys.argv[1]),sys.argv[2])
