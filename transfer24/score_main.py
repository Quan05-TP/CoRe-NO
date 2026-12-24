"""Verify locked exterior predictions before joining any reference."""
from pathlib import Path
import sys,json,csv
from hashlib import sha256
import numpy as np
from . import deploy as D, believe as J
A,L,F,B,G = D.A,D.L,D.F,D.B,D.G
PANELS = ("Wave-Layer","Wave-Gauss","DampedVal","Extreme","Dedalus")
WIDTH = (1,1,10,10,4)
COUNT = (240,240,119,12,800)
MASS = np.array([1.,1.,1.,1.,2.])/6.
Z = D.METHODS.index("Hold")
T = D.METHODS.index("End")
H = D.METHODS.index("Center")
PRIMARY = D.TESTS.index("JointProjection")
POLICIES = ("Level","Neutral","Long","Short")
INPUTS = "4db4923576ad15ff9dc5eeed1c4301e370f947a7f05dd5ff385530bd2b3690d4"
BIND = "3e5f310b9f6e36d891c6850cd0691b63bfec725294804849f53575a36debcb6c"


def table(f,rows):
    if not rows:
        raise ValueError("empty")
    keys = list(rows[0])
    if f.exists():
        with f.open()as h:
            source = list(csv.DictReader(h))
        if len(source)!=len(rows) or list(source[0])!=keys:
            raise ValueError(("different output",f))
        for a,b in zip(rows,source):
            for k,v in a.items():
                if isinstance(v,str):
                    if b[k]!=v:
                        raise ArithmeticError((f,k,v,b[k]))
                elif not np.isclose(float(v),float(b[k]),atol=1.e-11,rtol=2.e-8,equal_nan=True):
                    raise ArithmeticError((f,k,v,b[k]))
    else:
        with f.open("x",newline="")as h:
            t = csv.DictWriter(h,keys,lineterminator="\n")
            t.writeheader()
            t.writerows(rows)


def verify(root,pin):
    folder = root/"transfer"
    seal = folder/"seal.json"
    setup = folder/"setup.json"
    if D.sha(seal)!=pin or D.sha(setup)!=BIND:
        raise ValueError("receipts")
    doc = json.loads(seal.read_bytes())
    meta = json.loads(setup.read_bytes())
    if (doc["setup"]!=BIND or meta["inputs"]!=INPUTS or meta["methods"]!=list(D.METHODS)
            or meta["tests"]!=list(D.TESTS) or meta["profiles"]!=list(D.PROFILES)
            or meta["source"]!=D.code() or meta["rows"]!=4990):
        raise ValueError("plan")
    want = [[m,i,f"{m}_{i}.npz"]for m in B.MODES for i in range(8)]
    if [x[:3]for x in doc["files"]]!=want:
        raise ValueError("enrollment")
    for m,i,name,digest,price in doc["files"]:
        f = folder/name
        if D.sha(f)!=digest or D.existing(f,m,i,BIND)!=price:
            raise ValueError("fitted outputs")
    pilot = []
    for m in B.MODES:
        f = root/"physics"/m
        path = f/"manifest.json"
        if D.sha(path)!=A.PINS[m][0] or D.sha(f/"pilot.npz")!=json.loads(path.read_bytes())["pilot"]:
            raise ValueError("pilot digest")
        with np.load(f/"pilot.npz",allow_pickle=False)as h:
            v = np.stack([h["v0"],h["v2"]])
            if not np.isin(v,[0,1]).all() or v.shape!=(2,D.N):
                raise ValueError("pilot mask")
            pilot.append(v)
    if not np.array_equal(*pilot):
        raise ValueError("pilot leak")
    choices = np.vstack([pilot[0],np.zeros(D.N),np.ones(D.N)]).astype(int)
    return choices,meta,doc


def reference(root):
    # Curator-only pairing. Verify file bytes, every index range, the
    # exterior row of each example and the central signed increment.
    from . import cohort as Q
    blind = F.blind(root,INPUTS)
    ledger = json.loads((root/"blind"/"blind.json").read_bytes())
    f = root/"sealed"/"cohort.json"
    if D.sha(f)!=ledger["cohort"]:
        raise ValueError("input order")
    doc = json.loads(f.read_bytes())
    if doc["counts"]!=dict(zip(PANELS,COUNT)):
        raise ValueError("case counts")
    expected = [tag for tag,n in zip(PANELS,COUNT)for _ in range(n)]
    if [v["key"]for v in doc["entries"]]!=expected:
        raise ValueError("strata")
    xs,z,ids = [],[],set()
    for v in doc["entries"]:
        tag,n,i,a = v["key"],v["n"],v["index"],v["meta"]
        if n!=WIDTH[PANELS.index(tag)]or not isinstance(i,int)or (tag,i)in ids:
            raise ValueError("group")
        ids.add((tag,i))
        if tag=="Dedalus"and (a["part"]!=i//200 or a["cuts"]!=[17,42,67,92]):
            raise ValueError("thermal windows")
        folder = root/"sealed"/tag
        x,y = [folder/name/(str(i)+".npz")for name in ("cache","reference")]
        if D.sha(x)!=a["input"] or D.sha(y)!=a["response"]:
            raise ValueError("archived data")
        with np.load(x,allow_pickle=False)as h:
            xs.append(Q.projected(h["x"],n))
        with np.load(y,allow_pickle=False)as h:
            d = h["delta"].reshape(n,6,10,10).astype(float)
            z.append(d[:,-4:,3:7,:].copy().reshape(n,160))
    o = Q.order(len(blind))
    if not np.array_equal(np.concatenate(xs)[o],blind):
        raise ArithmeticError("permuted exterior")
    field = np.concatenate(z)
    if field.shape!=(D.N,160) or not np.isfinite(field).all():
        raise ValueError("reference")
    return field,o.argsort()


def cube(root,i):
    return [np.load(root/"transfer"/f"{m}_{i}.npz",allow_pickle=False)for m in B.MODES]


def choose(values,mask,order):
    # Rows are assembled only from the paid-for action for that policy.
    index = np.arange(len(order))
    for s in mask:
        v = values[0].copy()
        t = index[s==1]
        v[t] = values[1][t]
        yield v[order]


def read(root,i,mask,order,key):
    f = cube(root,i)
    try:
        values = [x[key]for x in f]
        yield from choose(values,mask,order)
    finally:
        for x in f:
            x.close()


def panels():
    i = 0
    for j,(tag,n,b) in enumerate(zip(PANELS,COUNT,WIDTH)):
        yield j,tag,slice(i,i+n*b),n,b
        i += n*b
    if i!=D.N:
        raise ValueError("number of samples")


def blockmean(v):
    # Inputs [window, variables ...]. Fixed equal width for each panel.
    return np.concatenate([v[s].reshape(n,b,*v.shape[1:]).mean(1)
                           for _,tag,s,n,b in panels()])


def comparison(y,a):
    # Evaluate all numerical predictions in float64, including nearly
    # exact agreement, without replacing small errors by zero.
    if not np.isfinite(a).all()or np.any(a[:,Z]):
        raise ValueError("prediction")
    err = np.mean(np.square(y[:,None]-a),axis=2)
    rmse = np.sqrt(err)
    win = (rmse<rmse[:,Z:Z+1]).astype(float)
    labels = J.labels(y,a[:,H])
    if not np.array_equal(labels[:,0],win[:,H]):
        raise ArithmeticError("directional and Euclidean comparisons disagree")
    return np.stack([blockmean(x)for x in (rmse,err,win)]),labels,rmse


def cutoff(y,a,tag):
    # All methods, not only the selected one.
    risk = L.rms(y[:,None]-a).reshape(4,200,4,-1)
    out = []
    def append(values,group,index):
        for j,name in enumerate(D.METHODS):
            out.append(dict(**tag,method=name,group=group,index=index,rmse=values[j],
                       skill=100.*(1.-values[j]/values[Z])))
    for j in range(4):
        append(risk[j].mean((0,1)),"part",j)
        append(risk[:,:,(j),:].mean((0,1)),"cut",(17,42,67,92)[j])
        append(np.delete(risk,j,axis=0).mean((0,1,2)),"omit",j)
    return out


def retain(t,prob,signal,loss):
    # Keep the highest probability examples. On a tied threshold take
    # identical fractional weights on all tied cases. Never use order.
    for f in (.25,.5,.75,1.):
        n = len(t)*f
        threshold = np.sort(prob)[-int(np.ceil(n))]
        high = (prob>threshold).astype(float)
        eq = (prob==threshold).astype(float)
        w = high+(n-high.sum())*eq/eq.sum()
        if not np.isclose(w.sum(),n):
            raise ValueError("ties")
        yield f,(t@w)/n,100.*(1.-(loss@w)/(signal@w).clip(1.e-30))


def recover(probs,truth,loss,meta):
    out,bins,sel = [],[],[]
    e = (probs.astype(float)-truth[:,None,:])**2
    for _,panel,s,n,b in panels():
        for j,method in enumerate(D.TESTS):
            z = probs[s,j].astype(float)
            info = dict(**meta,panel=panel,reader=method)
            for k,g in enumerate(J.GROUPS):
                y,a = truth[s,k],z[:,k]
                rate,est,br,auc,ece = J.measure(y,a)
                key = dict(**info,group=g)
                out.append(dict(**key,wins=rate,forecast=est,brier=br,auc=auc,ece=ece))
                if k==0 or j==PRIMARY:
                    for i,(mass,count,total)in enumerate(J.reliability(y,a)):
                        bins.append(dict(**key,decile=i,n=int(mass),correct=int(count),sum=total))
            for frac,rate,gain in retain(truth[s,0],z[:,0],loss[s,Z],loss[s,H]):
                sel.append(dict(**info,fraction=frac,wins=rate,skill=gain))
    return np.stack([blockmean(e[...,0]),blockmean(e[...,1:].mean(2))]),out,bins,sel


def phase(y,a,meta):
    # [window,method,4 time,5 depth,8 rays]. The estimand is a spatial
    # path phase from four increments rather than speed or true frequency.
    out = []
    for _,panel,s,n,b in panels():
        for j,profile in enumerate(D.PROFILES):
            signal = L.shape(y[s])
            predicted = L.shape(a[s,j].astype(float))
            for band in ("All","Low","High"):
                def split(u):
                    if band=="All":
                        return u
                    q = u.reshape(*u.shape[:-1],2,4)
                    avg = q.mean(-1,keepdims=True)
                    v = np.broadcast_to(avg,q.shape)if band=="Low"else q-avg
                    return v.reshape(u.shape)
                first,last = map(split,[signal,predicted])
                def quadrature(u):
                    return L.moments(u)[1]
                f,g = quadrature(first),quadrature(last)
                core_y,core_h = map(lambda t:L.combine(t[:,-1,3:5]),(first,last))
                value = L.rms(core_y-core_h).mean()
                base = L.rms(core_y).mean()
                def stats(v,w):
                    den = (np.vdot(v,v).real*np.vdot(w,w).real)**.5
                    align = (v.conj()*w).sum()/max(den,1.e-32)
                    return align.real,abs(align)
                for i in range(5):
                    r = f[:,i]
                    u = g[:,i]
                    ref = np.mean(np.abs(r)**2)
                    pred = np.mean(np.abs(u)**2)
                    mse = np.mean(np.abs(u-r)**2)
                    angle,coh = stats(r,u)
                    # Weight angular errors by both true and predicted
                    # cross-amplitudes, with no phase assigned to a zero ray.
                    c0 = r*f[:,0].conj()
                    c1 = u*g[:,0].conj()
                    cross = c1*c0.conj()
                    denom = np.sum(np.abs(cross))
                    cp = cross.sum()/max(denom,1.e-32)
                    out.append(dict(**meta,panel=panel,profile=profile,band=band,
                         depth=i+1,truth=ref,energy=pred,skill=100.*(1.-mse/max(ref,1.e-32)),
                         alignment=angle,coherence=coh,relative=cp.real,rotation=cp.imag,
                         relativeMass=denom,centerRMSE=value,centerSkill=100.*(1.-value/max(base,1.e-32))))
    return out


def timing(meta,doc):
    records,paced = [],[]
    for mode,index,name,digest,d in doc["files"]:
        f = meta["prices"][mode]
        fixed = sum(f["simulationFits"].values())
        priors = sum(f["inverse"])+f["chronology"]
        hist = 0.
        for m,(a,b)in d["propagation"].items():
            if a[-1]!=b[-1]:
                raise ValueError("charge")
            hist += a[-1]
            for budget,bill in zip(("timed","steps"),(a,b)):
                paced.append(dict(mode=mode,seed=index,arm=m,budget=budget,chosen=bill[0],
                             allowed=bill[1],cpu=bill[2],total=bill[3]))
        # Only one preparation pass for training arrays and one training
        # per timed/step pair. Wave fits on simulations are deterministic.
        pre = d["wave"]+d["heat"]+fixed+f["relay"][index]+hist+d["totalSetup"]
        shared = priors+d["inference"]
        records.append(dict(mode=mode,seed=index,trial="Bank",fit=pre,deploy=shared,total=pre+shared,
                     paths=fixed,net=f["relay"][index]+hist,wave=d["wave"],heat=d["heat"],
                     setup=d["totalSetup"],gate=d["readers"],inverse=priors,read=d["inference"]))
        for k,(sec,loading)in d["conventional"].items():
            records.append(dict(mode=mode,seed=index,trial=k,fit="",deploy="",total=loading+sec,
                      paths=0.,net=0.,wave=0.,heat=0.,setup=loading,gate=0.,inverse=0.,read=sec))
    return records,paced


def details(root,mask,order,truth,out,i):
    tag = lambda j:dict(policy=POLICIES[j],seed=i)
    main,cert = [],[]
    cal,sel,bins,paths,parts,route = [],[],[],[],[],[]
    y = truth[:,D.C]
    dec = read(root,i,mask,order,"decision")
    prob = read(root,i,mask,order,"confidence")
    for j,(a,v) in enumerate(zip(dec,prob)):
        r,t,loss = comparison(y,a)
        score,lines,b,w = recover(v,t,loss,tag(j))
        main.append(r)
        cert.append(score)
        cal.extend(lines)
        bins.extend(b)
        sel.extend(w)
        parts.extend(cutoff(y[-3200:],a[-3200:],tag(j)))
    del a,v,dec,prob
    # Evaluate fixed potential outcomes also on both pilot-selected sets.
    for j,motion in enumerate(read(root,i,mask,order,"profile")):
        paths.extend(phase(truth,motion,tag(j)))
    if i==0:
        for j,c in enumerate(read(root,i,mask,order,"branch")):
            for _,panel,s,n,b in panels():
                for z,k in enumerate(D.ROUTES):
                    ix = (c[s]==z)
                    route.append(dict(policy=POLICIES[j],panel=panel,route=k,
                           n=int(ix.sum()),short=int(mask[j,order[s]][ix].sum())))
    for name,t in zip(("calibration","select","bins","phase","thermal","routes"),
                      (cal,sel,bins,paths,parts,route)):
        if t:
            table(out/(name+".csv"),t)
    np.savez(out/"risk.npz",main=np.stack(main),evidence=np.stack(cert))


def run(root,pin,out):
    mask,meta,doc = verify(root,pin)
    truth,order = reference(root)
    out.mkdir(exist_ok=True,parents=True)
    for name in ("setup","seal"):
        f = out/(name+".json")
        src = root/"transfer"/f.name
        if f.exists()and D.sha(f)!=D.sha(src):
            raise ValueError("another experiment")
        f.write_bytes(src.read_bytes())
    price,pace = timing(meta,doc)
    table(out/"timings.csv",price)
    table(out/"epochs.csv",pace)
    for i in range(8):
        directory = out/("s"+str(i))
        directory.mkdir(exist_ok=True)
        details(root,mask,order,truth,directory,i)
        print("scored",i,flush=True)
    combine(out)


def combine(out):
    byname = {"main":[],"evidence":[]}
    for i in range(8):
        with np.load(out/f"s{i}"/"risk.npz",allow_pickle=False)as z:
            for k in byname:
                a = z[k]
                if not np.isfinite(a).all():
                    raise ValueError(k)
                byname[k].append(a)
    np.savez_compressed(out/"blocks.npz",**{k:np.stack(v,2)for k,v in byname.items()})
    print("joined",D.sha(out/"blocks.npz"),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
