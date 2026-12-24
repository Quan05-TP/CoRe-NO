"""Deployment behind a one-way 75-scalar interface. No reference readers.

The entire bank is available to each matched method. Emit all methods and
all diagnostics together. Group data and target values are held elsewhere.
"""
from hashlib import sha256
from pathlib import Path
import time,sys,json
import numpy as np
from . import judgment as J, receipts as A, reference as K, chronology as U
from . import mesh as M
F,R,S,L,G,B,C,T = A.F,J.R,J.S,J.L,J.G,J.B,J.C,J.T
INPUT = A.INPUT
REGISTRY = "874b8ac1b66bfbc1fa276c44fe807723518a863036a3a16a784c933fd108dd4c"
CLASSICAL = "4369a8755b5f5609db0a563ecdb37893f492e98a7217aa7968d82567782c5124"
METER = ["6732cf08e4dbdebd72d3c6e1ec2bae1d295b0a4390feb1b74642bd1ff069234f","274e3bb9f4613f6f0ceafbb7fdc7293d3f124881d1335fd970465bea13e4e3c4"]
PRIORS = ("Hold",)+K.METHODS
HARMONIC = ("Linear","First","Prior","Repair","Pursuit","Refit","Raw","Learned",
            "Uniform","Round","Product","Mirror","Average","Scale")
PACED = tuple("Fixed"+k for k in S.P.ARMS)
CLOCKS = tuple("Clock"+k for k in HARMONIC)
METHODS = J.STRATEGIES+PACED+CLOCKS+PRIORS
TESTS = J.TESTS
ROUTES = ("Wave","Clock","Heat","Refined")
PROFILES = ("Ensemble","Single","PathMean","Final","Profile","Mean","Leave",
            *S.P.ARMS,*PACED)
N = 4990
REPEATS = 8


def sha(p):
    return F.sha(p)


def encoded(d):
    return sha256(json.dumps(d,allow_nan=False,sort_keys=True).encode()).hexdigest()


def code():
    paths = sorted(Path(__file__).parent.glob("*.py"))
    include = [p for p in paths if not p.name.startswith(("analysis_","test_","score_"))]
    # Lock the full non-test code base used to issue forecasts. Analysis
    # and unrelated studies of the crossed impulse trial are separate.
    return {p.name:sha(p)for p in include if not p.name.startswith("age_")}


def verify(root,mode,index):
    f = root/"comparators"/"registry.json"
    if sha(f)!=REGISTRY or json.loads(f.read_bytes())[mode][index]!=T.line(root,mode,index):
        raise ValueError("source receipt")
    if F.sha(root/"chronology"/mode/"manifest.json")!=METER[B.MODES.index(mode)]:
        raise ValueError("times")
    return json.loads((root/"chronology"/mode/"manifest.json").read_bytes())["ledger"]


def conventional(root):
    files = [root/"comparators"/m/"prior"/(k+".npz")for m in B.MODES for k in K.METHODS]
    if sha256("".join(sha(f)for f in files).encode()).hexdigest()!=CLASSICAL:
        raise ValueError("conventional bank")


def preflight(root):
    rows = A.check(root)
    conventional(root)
    prices = {}
    for m,(pilot,time_,fee)in zip(B.MODES,rows):
        for j in range(REPEATS):
            cells = verify(root,m,j)
        if len(cells)!=(N+F.CHUNK-1)//F.CHUNK:
            raise ValueError("tiles")
        if any(h!=sha(root/"chronology"/m/k)for k,h,_ in cells):
            raise ValueError("time block")
        # Costs on simulated samples are separate from deployment costs.
        sim = {}
        for tag in ("refit","paths"):
            val = []
            for fold in ("fit","cal"):
                files = sorted((root/tag/m/fold).glob("*.npz"))
                size = F.P.BATCH if tag=="paths"else M.J.BATCH
                if len(files)*size!=M.J.STOCK[fold]:
                    raise ValueError((tag,fold,"blocks"))
                for f in files:
                    with np.load(f,allow_pickle=False)as z:
                        val.append(float(z["cpu"]))
            sim[tag] = sum(val)
        prices[m] = dict(inverse=time_,chronology=sum(k[2]for k in cells),
                         relay=fee,simulationFits=sim)
    dest = root/"transfer"
    dest.mkdir(parents=True,exist_ok=True)
    rec = dict(prices=prices,inputs=INPUT,registry=REGISTRY,source=code(),prior=CLASSICAL,
               time=METER,policy=["Level","Neutral","Long","Short"],methods=list(METHODS),
               tests=list(TESTS),profiles=list(PROFILES),groups=list(J.GROUPS),
               modes=list(B.MODES),repeats=REPEATS,rows=N,nomination="End",
               probability="JointProjection",action="Center",pairs=J.PAIR)
    target = dest/"setup.json"
    if target.exists() and encoded(json.loads(target.read_bytes()))!=encoded(rec):
        raise ValueError("different source or costs")
    target.write_bytes((json.dumps(rec,sort_keys=True,indent=1)+"\n").encode())
    print("inputs",sha(target),len(METHODS),len(TESTS),len(PROFILES),prices,flush=True)


def physical(x,p,q,v,t,branch):
    # Branch 1 unresolved and all accepted numerical homogeneous fits.
    j = v["index"]
    k = (branch[j]==1)|(branch[j]==3)
    loc = j[k]
    if not len(loc):
        return
    rows = v["trial"][k]
    base = rows[:,14:].copy()
    a = branch[loc]==3
    if np.any(a):
        base[a] = t["Infer"]
    prob = 1./(1.+rows[:,0]/.003)
    p["decision"][loc] = base[:,None]
    p["confidence"][loc] = prob[:,None,None]
    p["defect"][loc] = rows[:,0]
    path = q["res_paths"][k].copy()
    if a.any():
        path[a] = v["path"]
    p["profile"][loc] = path[:,None]
    p["profile"][loc,1] = q["res_paths"][k]
    outputs = dict(Linear=q["res_linear"][k],First=q["res_first"][k,14:],
                   Prior=q["res_previous"][k,14:],Repair=q["res_best"][k,14:],
                   Pursuit=rows[:,14:])
    for tag in ("Refit","Raw","Learned","Uniform","Round","Product","Mirror","Average","Scale"):
        y = rows[:,14:].copy()
        if a.any():
            y[a] = v["action_"+tag] if tag in ("Refit","Raw","Learned")else t[tag]
        outputs[tag] = y
    for name,vv in outputs.items():
        p["decision"][loc,METHODS.index("Clock"+name)] = vv
    if a.any():
        p["clock"][loc[a]] = t["Evidence"]


def zeros(n):
    return dict(decision=np.full((n,len(METHODS),16),np.nan,dtype="f8"),
                confidence=np.full((n,len(TESTS),5),np.nan,dtype="f4"),
                profile=np.full((n,len(PROFILES),160),np.nan,dtype="f4"),
                branch=np.full(n,-1,dtype="i1"),defect=np.full(n,np.nan),
                clock=np.zeros((n,5),dtype="f8"))


def common(p,i,items):
    for name,motion in items.items():
        p["profile"][i,PROFILES.index(name)] = motion


def assign(p,i,vals,cert,paths,more):
    cent = vals["Center"]
    pred = np.stack([vals.get(k,more.get(k,cent))for k in METHODS],1)
    p["decision"][i] = pred
    p["confidence"][i] = np.stack([cert[k]for k in TESTS],1)
    p["defect"][i] = paths.weighted(paths.error)
    avg = paths.weighted(paths.paths)
    p["profile"][i] = avg[:,None]


def initialize(root,m,index):
    start = time.process_time()
    networks = S.heatnet(root,m,index)
    hp = root/"comparators"/m
    wave = G.load(hp/"model.npz")
    (_,wc) = G.load(hp/"cal.npz")
    (heat,ht) = G.load(hp/("heat"+str(index))/"model.npz")
    (_,hc) = G.load(hp/("heat"+str(index))/"cal.npz")
    hourly = {}
    fixed = {}
    for k in S.P.ARMS:
        name = S.P.location(root,m,index,k)
        fixed[k],bill = S.P.load(name,m,k,S.P.SEEDS[index],"step")
        if bill[3]!=networks[2][k][3]:
            raise ValueError("different fit")
        hourly[k] = [networks[2][k],bill]
    correction = J.fit(J.packets(root,m,index))
    cost = dict(wave=wave["cpu"]+wc,heat=ht+hc,propagation=hourly,readers=correction["seconds"],
                totalSetup=time.process_time()-start)
    return (wave,heat,networks,fixed,correction),cost


def tile(mode,x,q,v,t,w,bundle):
    if x.ndim!=2 or x.shape[1]!=75 or not np.isfinite(x).all():
        raise ValueError("observations")
    p = zeros(len(x))
    a = v["accept"]
    branch = np.where(a,3,q["branch"])
    if not np.array_equal(v["index"],np.flatnonzero(branch!=2)):
        raise ValueError("order")
    p["branch"][:] = branch
    wave,heat,networks,fixed,rule = bundle
    physical(x,p,q,v,t,branch)
    ix,r = M.partition(q)
    if len(ix):
        paths,d = R.apply_wave(wave,x[ix],r,w)
        vals,cert = J.read(rule,paths,d,0,mode)
        keep = ~a[ix]
        assign(p,ix,vals,cert,paths,{})
        if not keep.all():
            # An accepted correction overrides only its own older solution.
            physical(x,p,q,v,t,branch)
        ids = ix[keep]
        p0 = paths.paths[keep]
        common(p,ids,dict(Single=p0[:,0],PathMean=p0[:,:6].mean(1),
                           Final=p0[:,8:].mean(1),Profile=p0[:,6:8].mean(1),
                           Mean=p0.mean(1),Leave=p0[:,1:6].mean(1)))
    i = np.flatnonzero(branch==2)
    if len(i):
        z = x[i].astype("f4")
        paths = S.heater(networks,mode,z)
        vals,cert = J.read(rule,paths,R.apply_heat(heat,paths),1,mode)
        fixed_paths = {"Fixed"+k:S.P.G.orbit(m,z).mean(1).astype(float)for k,m in fixed.items()}
        alt = {k:q[:,C]for k,q in fixed_paths.items()}
        assign(p,i,vals,cert,paths,alt)
        f = paths.paths
        d = dict(Single=f[:,0],PathMean=f[:,:3].mean(1),Final=f[:,3:10].mean(1),
                 Profile=f[:,1],Mean=f[:,:10].mean(1),Leave=f[:,10:].mean(1))
        d.update({k:f[:,3+j]for j,k in enumerate(S.P.ARMS)})
        common(p,i,dict(**d,**fixed_paths))
    p["decision"][:,METHODS.index("Hold")] = 0.
    return p


def validate(a,n):
    expected = zeros(1)
    for k,v in expected.items():
        b = a[k]
        if (b.dtype!=v.dtype or b.shape!=(n,*v.shape[1:]) or not np.isfinite(b).all()):
            raise ValueError(("output",k,b.shape,b.dtype))
    if (np.any(a["decision"][:,METHODS.index("Hold")])or
            not np.isin(a["branch"],np.arange(4)).all()or
            np.any((a["confidence"]<0.)|(a["confidence"]>1.))):
        raise ValueError("constraints")


def existing(target,m,index,pin):
    with np.load(target,allow_pickle=False)as z:
        if str(z["setup"])!=pin or str(z["layout"])!=m or int(z["replica"])!=index:
            raise ValueError(target)
        validate(z,N)
        return json.loads(str(z["fees"]))


def run(root,m,index,pin):
    path = root/"transfer"
    setup = path/"setup.json"
    if (sha(setup)!=pin or json.loads(setup.read_bytes())["source"]!=code() or
           index not in range(REPEATS) or m not in B.MODES):
        raise ValueError("program or task")
    ledger = verify(root,m,index)
    target = path/f"{m}_{index}.npz"
    if target.exists():
        existing(target,m,index,pin)
        print("verified",target.name,sha(target),flush=True)
        return
    conventional(root)
    models,costs = initialize(root,m,index)
    start = time.process_time()
    all_ = zeros(N)
    n = 0
    for j,(s,x,q,_,f)in enumerate(F.batches(root,m,INPUT)):
        exp = root/"expanded"/m/f.name
        v,_ = U.S.read(exp,x,f)
        g = root/"chronology"/m/f.name
        t,price = U.read(g,sha(exp),v)
        if ledger[j]!=[g.name,sha(g),price]or s!=n:
            raise ValueError("tiles")
        ix,r = M.partition(q)
        w = None
        if len(ix):
            w,_ = M.J.load(root/"finer"/m/f.name,x[ix],r,m)
        a = tile(m,x,q,v,t,w,models)
        validate(a,len(x))
        n += len(x)
        for k in a:
            all_[k][s:n] = a[k]
        if j%10==0:
            print("issued",m,index,n,round(time.process_time()-start,3),flush=True)
    if n!=N:
        raise ValueError("missing data")
    costs["inference"] = time.process_time()-start
    costs["conventional"] = {}
    for k in K.METHODS:
        f = root/"comparators"/m/"prior"/(k+".npz")
        with np.load(f,allow_pickle=False)as z:
            all_["decision"][:,METHODS.index(k)] = z["prediction"]
            costs["conventional"][k] = [float(z["seconds"]),float(z["load"])]
    validate(all_,N)
    temp = target.with_suffix(".part.npz")
    np.savez(temp,**all_,setup=pin,replica=index,layout=m,fees=json.dumps(costs,allow_nan=False))
    existing(temp,m,index,pin)
    temp.replace(target)
    print("saved",target.name,sha(target),round(costs["inference"],3),flush=True)


def seal(root,pin):
    home = root/"transfer"
    if sha(home/"setup.json")!=pin:
        raise ValueError("setup")
    preflight(root)
    if sha(home/"setup.json")!=pin:
        raise ValueError("after")
    entries = []
    for m in B.MODES:
        for j in range(REPEATS):
            target = home/f"{m}_{j}.npz"
            fees = existing(target,m,j,pin)
            entries.append([m,j,target.name,sha(target),fees])
    end = home/"seal.json"
    rec = dict(setup=pin,files=entries)
    if end.exists() and json.loads(end.read_bytes())!=rec:
        raise ValueError("sealed elsewhere")
    end.write_bytes((json.dumps(rec,sort_keys=True,indent=1,allow_nan=False)+"\n").encode())
    print("predictions",sha(end),flush=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    if sys.argv[2]=="preflight":
        preflight(root)
    elif sys.argv[2]=="seal":
        seal(root,sys.argv[3])
    else:
        for i in map(int,sys.argv[4:]):
            run(root,sys.argv[2],i,sys.argv[3])
