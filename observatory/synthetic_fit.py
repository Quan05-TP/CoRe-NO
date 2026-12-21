"""H10 source-only CPU stress test, see SYNTHETIC_FIT.md."""
import os
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import time

import numpy as np
import torch
from pathway import train as loss
from subspace import physical
from . import inputs, modes
from .conditional import MODES, OFFSET

NAMES = ("full","direct","static")
SEEDS = (18311,18312,18313)
TRAIN = {"fixed":("source",), "mixed":("source","wave","advection")}
BASIS = ("shared","partial","new")
KINDS = ("wave","advection")
NOISE = (0., .05)
NOISE_SEED = 533
PROBES = np.indices((10,10)).reshape(2,-1).T + 5
CENTER = np.flatnonzero(np.all((PROBES >= 8) & (PROBES < 12),axis=1))
HARD_CAP = 3000
BATCH = 16
INTERVAL = 100
WARM = 1200
PATIENCE = 8
LAYOUT_SHA = "9845cefb5b9b6cdc6da9add47ef36c37ec7127959a449f0e870358c374bdd0ae"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def dump(path, record):
    bits = (json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():
        check(path.read_bytes()==bits, "incompatible receipt "+str(path))
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(bits)
    tmp.replace(path)


def coords(path):
    check(digest(path)==LAYOUT_SHA, "Acoustic layout hash mismatch")
    sites = np.array(json.loads(path.read_bytes())["Target"])
    inputs.mask(sites)
    return sites


def frequencies(family):
    if family=="shared":
        return MODES
    if family=="partial":
        return MODES+OFFSET
    if family=="new":
        rng = np.random.default_rng(391432)
        theta = rng.uniform(0,np.pi,5)
        radii = rng.uniform(.25,.95,5)
        return radii[:,None]*np.column_stack((np.cos(theta),np.sin(theta)))
    raise ValueError(family)


def sample(sites, kind, basis, noise, seed, n):
    """Return observed exterior 0:5 and supervised interior 5:7 only."""
    rng = np.random.default_rng(seed)
    k = frequencies(basis)
    mag = np.linalg.norm(k,axis=1)
    amp = rng.normal(size=(n,len(k)))+1j*rng.normal(size=(n,len(k)))
    if kind=="source":
        pole = 1j*np.linspace(.31,2.7,len(k))[None,:]-.025
    elif kind=="wave":
        pole = 1j*rng.uniform(.3,1.75,(n,1))*rng.choice([-1,1],(n,len(k)))*mag
    elif kind=="advection":
        pole = 1j*(rng.uniform(-1.25,1.25,(n,2))@k.T)-rng.uniform(.02,.15,(n,1))*mag**2
    else:
        raise ValueError(kind)
    series = amp[:,None,:]*np.exp(pole[:,None,:]*np.arange(7)[None,:,None])
    x = (series[:,:5] @ np.exp(-1j*sites@k.T).T).real
    y = (series[:,5:] @ np.exp(-1j*PROBES@k.T).T).real
    if noise:
        noise_unit = np.sqrt(.5*(abs(amp)**2).sum(1))[:,None,None]
        x = x + noise*noise_unit*np.random.default_rng(seed+NOISE_SEED).normal(size=x.shape)
    return x,y


def source(sites,protocol,split):
    n,seed = {"train":(768,830101),"validation":(192,840101)}[split]
    kinds = TRAIN[protocol]
    chunks = [sample(sites,t,"shared",0.,seed+i,n//len(kinds)) for i,t in enumerate(kinds)]
    return tuple(np.concatenate(group) for group in zip(*chunks))


def normalized(sites,x):
    mu = x[:,-1:].mean(2,keepdims=True)
    sd = np.sqrt(((x-mu)**2).mean((1,2),keepdims=True)).clip(1e-8)
    z = ((x-mu)/sd).astype("f4")
    out = []
    with inputs.layout(sites):
        for start in range(0,len(z),96):
            sl = z[start:start+96]
            grid = np.zeros((len(sl),5,20,20),dtype=np.float32)
            grid[:,:,inputs.mask(sites)] = sl
            out.append(physical.predict(grid)["SpectralProbe"])
    prior = np.concatenate(out).astype("f4")
    check(np.isfinite(prior).all(),"invalid analytic prior")
    return torch.from_numpy(z),torch.from_numpy(prior),mu,sd


def data(sites,protocol,split):
    x,y = source(sites,protocol,split)
    z,p,m,s = normalized(sites,x)
    return z,p,torch.from_numpy(((y-m)/s).astype("f4"))


def make(name,seed):
    # Set only the CPU generator. This diagnostic never enumerates devices.
    torch.random.default_generator.manual_seed(seed)
    return modes.ModalOperator(name).cpu()


def evaluate_tensor(model,xy,x,p):
    return torch.cat([model(x[k:k+32],xy,p[k:k+32])[0]
                      for k in range(0,len(x),32)])


def fit(sites,train,val,protocol,name,seed,out,pin):
    stem = f"{protocol}.{name}.{seed}"
    receipt = out/"models"/(stem+".json")
    weights = receipt.with_suffix(".pt")
    if receipt.exists():
        result = json.loads(receipt.read_bytes())
        check(result["weights"]==digest(weights) and result["pin"]==pin,"restart mismatch")
        return result
    begin = time.perf_counter()
    cpu_begin = time.process_time()
    x,p,y = train
    v,q,w = val
    xy = torch.as_tensor(sites,dtype=torch.long)
    net = make(name,seed)
    rng = torch.Generator(device="cpu").manual_seed(seed+104)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    history = []
    with torch.no_grad():
        prior_score = float(loss.objective(q,w))
        initial = float(loss.objective(evaluate_tensor(net,xy,v,q),w))
    best, stall = float("inf"),0
    update_wall = 0.
    for step in range(1,HARD_CAP+1):
        begin_update = time.perf_counter()
        net.train()
        idx = torch.randint(len(x),(BATCH,),generator=rng)
        opt.zero_grad(set_to_none=True)
        lr = .00015+.00185*(1+np.cos(np.pi*(step-1)/HARD_CAP))*.5
        opt.param_groups[0]["lr"] = float(lr)
        pred = net(x[idx],xy,p[idx])[0]
        value = loss.objective(pred,y[idx])
        value.backward()
        opt.step()
        update_wall += time.perf_counter()-begin_update
        if step%INTERVAL==0:
            with torch.no_grad():
                net.eval()
                score = float(loss.objective(evaluate_tensor(net,xy,v,q),w))
            check(np.isfinite(score),"validation")
            history.append(dict(step=step,val=score,train_last=float(value.detach())))
            stall = 0 if score < best-1e-4 else stall+1
            if score < best:
                best,best_step = score,step
                state = deepcopy(net.state_dict())
            if step>=WARM and stall>=PATIENCE:
                break
    receipt.parent.mkdir(parents=True,exist_ok=True)
    tmp = weights.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(weights)
    result = dict(protocol=protocol,arm=name,seed=seed,prior=prior_score,initial=initial,
                  steps=step,best=best,best_step=best_step,deploy=best<prior_score,
                  history=history,cpu_s=time.process_time()-cpu_begin,
                  wall_s=time.perf_counter()-begin,update_wall_s=update_wall,
                  parameters=sum(a.numel() for a in net.parameters() if a.requires_grad),
                  weights=digest(weights),pin=pin)
    dump(receipt,result)
    print(stem,step,best_step,"%.5f -> %.5f"%(initial,best),
          "use weights",result["deploy"],"wall %.1f"%result["wall_s"],flush=True)
    return result


def train_models(sites,out):
    from threadpoolctl import threadpool_info
    threads = {a["prefix"]:a["num_threads"] for a in threadpool_info()}
    check(all(n==1 for n in threads.values()),"BLAS/OpenMP thread limit")
    check(torch.get_num_threads()==torch.get_num_interop_threads()==1,"CPU threads")
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","expected hidden accelerators")
    start = time.perf_counter()
    base = dict(step_cap=HARD_CAP,batch=BATCH,patience=PATIENCE,min_steps=WARM,
                seeds=SEEDS,arms=NAMES,design="Acoustic.Target",layout_sha=LAYOUT_SHA,
                source=TRAIN,sites=sites.tolist(),versions=dict(numpy=np.__version__,
                torch=torch.__version__),threads=threads,
                fit_code=sha256(Path(__file__).read_bytes().split(b"# END-OF-"+b"TRAINING")[0]).hexdigest(),
                files={Path(mod.__file__).name:digest(mod.__file__)
                       for mod in (modes,inputs,loss,physical)})
    dump(out/"protocol.json",base)
    pin = digest(out/"protocol.json")
    arrays = {}
    for proto in TRAIN:
        arrays[proto] = [data(sites,proto,split) for split in ("train","validation")]
    print("Synthetic input/prior prep %.3fs"%(time.perf_counter()-start),flush=True)
    records = {}
    for seed in SEEDS:
        for name in NAMES:
            for proto in TRAIN:
                record = fit(sites,*arrays[proto],proto,name,seed,out,pin)
                records[f"{proto}.{name}.{seed}"] = record["weights"]
    dump(out/"seal.json",dict(training=pin,weights=records))
    print("SEALED",len(records),"checkpoints",flush=True)


# END-OF-TRAINING

def latent_future(x,encoder):
    """Fit poles from four consecutive ratios pooled by complex LS."""
    z = x @ encoder
    a,b = z[:,:-1],z[:,1:]
    p = (a.conj()*b).sum(1)/np.maximum((abs(a)**2).sum(1),1e-20)
    p = p/np.maximum(1.,abs(p))
    return z[:,-1:]*np.stack((p,p*p),axis=1)


def solve_encoder(x,method):
    """Recover coordinates from exterior readings alone, without spatial frequencies."""
    x = x.astype("f8")
    _,s,vh = np.linalg.svd(x.reshape(-1,15),full_matrices=False)
    r = int((s>s[0]*1e-6).sum())
    basis = vh[:r].T
    z = x @ basis
    meta = dict(rank=r)
    if method=="DMDModal":
        a = z[:,:-1].reshape(-1,r)
        b = z[:,1:].reshape(-1,r)
        step = np.linalg.lstsq(a,b,rcond=1e-10)[0]
        _,vectors = np.linalg.eig(step)
    elif method=="PencilModal":
        a,b,c = [z[:,k:k+3].reshape(-1,r) for k in range(3)]
        q = .5*(a[:,:,None]*c[:,None,:]+c[:,:,None]*a[:,None,:])-b[:,:,None]*b[:,None,:]
        i,j = np.triu_indices(r)
        design = q[:,i,j]*np.where(i==j,1.,2.)
        _,s,vh = np.linalg.svd(design,full_matrices=False)
        # A rank-one symmetric form for every geometric sequence is null.
        # When those forms span the full nullspace, the eigenvectors of
        # A @ inv(B) separate their factors, up to permutation and scale.
        nullity = int((s<s[0]*1e-6).sum())
        check(nullity==r and len(s)>r,"no separated quadratic nullspace")
        forms = np.zeros((r,r,r))
        forms[:,i,j] = vh[-r:]
        forms[:,j,i] = vh[-r:]
        coeff = np.random.default_rng(1002).normal(size=(2,r))
        left,right = np.einsum("ji,ikl->jkl",coeff,forms)
        step = np.linalg.solve(right.T,left.T).T
        roots,vectors = np.linalg.eig(step)
        gaps = np.abs(roots[:,None]-roots[None,:])
        np.fill_diagonal(gaps,np.inf)
        check(gaps.min()>1e-8,"repeated spectral quotient")
        meta.update(nullity=nullity,bottom_gap=float(s[-r-1]/max(s[-r],1e-16)),
                    eigengap=float(gaps.min()))
    else:
        raise ValueError(method)
    encoder = basis @ vectors
    meta["condition"] = float(np.linalg.cond(encoder))
    return encoder,meta


def analytic_fit(x,y,method):
    """Use the same normalized source observations and two future targets as H10."""
    check(x.shape[1:]==(5,15) and y.shape==(len(x),2,100),"permitted source shapes")
    if method=="Linear":
        a = x.astype("f8").reshape(len(x),-1)
        b = y.astype("f8").reshape(len(y),-1)
        # Fixed ridge to suppress numerical null directions in FP32.
        coeff = np.linalg.solve(a.T@a+.001*np.eye(75),a.T@b)
        return lambda query:(query.reshape(len(query),-1)@coeff).reshape(-1,2,100),{}
    encoder,meta = solve_encoder(x,method)
    z = latent_future(x,encoder).reshape(-1,encoder.shape[1])
    # Fit a single real-output decoder on both horizons. Neither y0 nor
    # any other interior snapshots during the observation window are used.
    decoder = np.linalg.lstsq(z,y.astype("f8").reshape(-1,100),rcond=1e-9)[0]
    return lambda query:(latent_future(query,encoder)@decoder).real,meta


def privileged(sites):
    """Legacy exact calibration panel with protected concurrent source labels."""
    from . import conditional
    k,series,_ = conditional.signals("source",22398)
    x = (series[:,:2]@np.exp(-1j*sites@k.T).T).real
    y0 = (series[:,0]@np.exp(-1j*PROBES@k.T).T).real
    u,s,_ = np.linalg.svd(x[:,0].T,full_matrices=False)
    basis = u[:,s>1e-10*s[0]]
    transfer = basis.T@x[:,1].T@np.linalg.pinv(basis.T@x[:,0].T)
    _,v = np.linalg.eig(transfer)
    ext = basis@v
    decoder = (np.linalg.pinv(x[:,0])@y0).T @ ext
    encoder = np.linalg.pinv(ext).T

    def predict(obs):
        z = obs @ encoder
        a,b = z[:,:-1],z[:,1:]
        p = (a.conj()*b).sum(1)/np.maximum((abs(a)**2).sum(1),1e-24)
        return ((z[:,-1:]*np.stack((p,p*p),axis=1))@decoder.T).real
    return predict


def known_basis(sites,basis,x):
    """Privileged query-frequency diagnostic, with unknown per-case poles."""
    k = frequencies(basis)
    a = sites@k.T
    design = np.column_stack((np.cos(a),np.sin(a)))
    check(np.linalg.matrix_rank(design)==10,"privileged sensing rank")
    decoder = np.exp(-1j*PROBES@k.T).T
    weights = np.linalg.pinv(design).T
    encoder = weights[:,:5]+1j*weights[:,5:]
    return (latent_future(x,encoder)@decoder).real


def frozen_basis(sites,normalized_query):
    """Use only the first fixed H10 dictionary and an additional constant."""
    default = make("full",SEEDS[0]).base[0].detach().numpy().astype(float)
    a = (sites-9.5)@default.T
    design = np.column_stack((np.cos(a),np.sin(a),np.ones(len(a))))
    readout = np.exp(-1j*(PROBES-9.5)@default.T).T
    w = np.linalg.pinv(design).T
    encoder = w[:,:5]+1j*w[:,5:10]
    offset = (normalized_query@w[:,-1]).mean(1)[:,None,None]
    return (latent_future(normalized_query,encoder)@readout).real+offset


def error_arrays(pred, truth):
    check(pred.shape==truth.shape and np.isfinite(pred).all(),"forecast or shape")
    err = pred-truth
    motion = pred[:,1,CENTER]-pred[:,0,CENTER]
    target = truth[:,1,CENTER]-truth[:,0,CENTER]
    return dict(center=np.sqrt(((motion-target)**2).mean(1)),
                field=np.sqrt((err*err).mean((1,2))),target_energy=(target*target).mean(1),
                pred_energy=(motion*motion).mean(1),dot=(motion*target).mean(1))


def metrics(values):
    amp = values["pred_energy"].mean()
    target = values["target_energy"].mean()
    cosine = values["dot"].mean()/np.sqrt(amp*target) if amp>0 else 0.
    return dict(center_rmse=float(values["center"].mean()),
                field_rmse=float(values["field"].mean()),
                pooled_skill_pct=float(100*(1-(values["center"]**2).mean()/target)),
                cosine=float(cosine),rms_ratio=float(np.sqrt(amp/target)))


def write_table(path,rows):
    buf = StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    bits = buf.getvalue().encode()
    if path.exists():
        check(bits==path.read_bytes(),"changed table "+str(path))
    else:
        path.write_bytes(bits)


def summarize_panel(panel,forecasts,truth,detailed,summary,effects):
    table = {}
    for method,preds in forecasts.items():
        per_seed = []
        for seed,pred in preds.items():
            values = error_arrays(pred,truth)
            per_seed.append(values)
            detailed.append(dict(**panel,method=method,seed=seed,**metrics(values)))
        stacked = {key:np.stack([v[key] for v in per_seed]) for key in per_seed[0]}
        table[method] = stacked["center"]
        summary.append(dict(**panel,method=method,seeds=len(preds),n=len(truth),**metrics(stacked)))
    rng = np.random.default_rng(178891)
    draws = rng.multinomial(len(truth),np.full(len(truth),1/len(truth)),size=5000)
    for method in ("full","direct","PencilModal"):
        if method not in table:
            continue
        a = table[method]
        others = ["Zero","SpectralProbe","Linear","DMDModal","PencilModal","Modal","KnownBasis","FrozenBasis",
                  "static","direct","full","full_no_gate",method+"_init"]
        for control in others:
            if control==method or control not in table:
                continue
            b = table[control]
            # Mean paired trajectory RMSE first, averaged over fixed seeds.
            # Omit gain percentages against a numerically exact solution.
            paired = b.mean(0)-a.mean(0)
            gain,lo,hi = None,None,None
            if b.mean()>1e-5:
                gain = float(100*(1-a.mean()/b.mean()))
                boot = 100*(1-(draws@a.mean(0))/(draws@b.mean(0)))
                lo,hi = np.quantile(boot,[.025,.975])
            dlo,dhi = np.quantile(draws@paired/len(truth),[.025,.975])
            n = max(len(a),len(b))
            wins = int((a.mean(1)<b.mean(1)).sum())
            effects.append(dict(**panel,method=method,control=control,rmse_reduction=float(paired.mean()),
                                diff_lo95=dlo,diff_hi95=dhi,gain_pct=gain,lo95=lo,hi95=hi,
                                seed_wins=wins,seeds=n,trajectory_wins=int((paired>0).sum())))


def load_trained(out,protocol):
    sealed = json.loads((out/"seal.json").read_bytes())
    check(sealed["training"]==digest(out/"protocol.json"),"training seal")
    pairs,receipts = {},[]
    for name in NAMES:
        for seed in SEEDS:
            stem = f"{protocol}.{name}.{seed}"
            path = out/"models"/(stem+".pt")
            record = json.loads(path.with_suffix(".json").read_bytes())
            check(record["weights"]==digest(path)==sealed["weights"][stem],"weights seal")
            check(record["pin"]==sealed["training"],"training pin")
            net = make(name,seed)
            pairs[name+"_init",seed] = net.eval(),True
            trained = make(name,seed)
            trained.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            pairs[name,seed] = trained.eval(),record["deploy"]
            receipts.append({k:v for k,v in record.items() if k!="history"})
    return pairs,receipts


def panel_set(sites):
    for kind in KINDS:
        for basis in BASIS:
            for noise in NOISE:
                seed = 970211 if kind=="wave" else 981211
                x,y = sample(sites,kind,basis,noise,seed,384)
                t = time.perf_counter()
                z,p,m,s = normalized(sites,x)
                dt = time.perf_counter()-t
                yield dict(case=kind,basis=basis,noise=noise),x,y,z,p,m,s,dt


def diagnostic(net,xy,z,p):
    # Unblended response and gate sensitivity are read off frozen weights.
    # Keep this second forward pass outside the inference benchmark.
    chunks = [net.diagnostics(z[i:i+32],xy,p[i:i+32]) for i in range(0,len(z),32)]
    def stack(key):
        return torch.cat([a[key] for a in chunks])
    weights = stack("weights")
    gate = stack("gate")[:,CENTER.tolist(),:]
    entropy = -(weights * weights.clamp_min(1e-20).log()).sum(1)
    return stack("modal").numpy(), dict(
        basis_first=float(weights[:,0].mean()),dominant_weight=float(weights.max(1).values.mean()),
        weight_entropy=float(entropy.mean()), gate_mid=float(gate[...,0].mean()),
        gate_change=float(gate[...,1].mean()),mismatch=float(stack("mismatch").mean()),
        uncertainty=float(stack("motion_scale")[:,CENTER.tolist()].mean()))


def evaluate(sites,out):
    start,cpu = time.perf_counter(),time.process_time()
    protocol_settings = json.loads((out/"protocol.json").read_bytes())
    src = Path(__file__).read_bytes().split(b"# END-OF-"+b"TRAINING")[0]
    check(protocol_settings["fit_code"]==sha256(src).hexdigest(),"different training implementation")
    for mod in (modes,inputs,loss,physical):
        check(protocol_settings["files"][Path(mod.__file__).name]==digest(mod.__file__),"code mismatch")
    xy = torch.as_tensor(sites,dtype=torch.long)
    records, detailed, summary, effects, costs, diagnostics = [],[],[],[],[],[]
    bank, regressors, conditions = {},{},{}
    begin = time.perf_counter()
    ref = privileged(sites)
    costs.append(dict(protocol="extra",method="Modal",stage="fit",n=128,
                      wall_s=time.perf_counter()-begin))
    for protocol in TRAIN:
        bank[protocol],fitted = load_trained(out,protocol)
        records.extend(fitted)
        x,_,t = data(sites,protocol,"train")
        v,q,w = data(sites,protocol,"validation")
        for method in ("Linear","DMDModal","PencilModal"):
            begin = time.perf_counter()
            fn,meta = analytic_fit(x.numpy(),t.numpy(),method)
            duration = time.perf_counter()-begin
            costs.append(dict(protocol=protocol,method=method,stage="fit",n=len(x),wall_s=duration))
            val = float(loss.objective(torch.from_numpy(fn(v.numpy())),w))
            check(np.isfinite(val),"invalid decoder")
            meta["validation_loss"] = val
            conditions[protocol+"."+method] = meta
            regressors[protocol,method] = fn
    for panel,x,y,z,p,m,s,dt in panel_set(sites):
        costs.append(dict(protocol="shared",method="SpectralProbe",stage="predict",n=len(x),wall_s=dt))
        begin = time.perf_counter()
        modal = ref(x)
        costs.append(dict(protocol="extra",method="Modal",stage="predict",n=len(x),
                          wall_s=time.perf_counter()-begin))
        begin = time.perf_counter()
        oracle = known_basis(sites,panel["basis"],x)
        costs.append(dict(protocol="extra",method="KnownBasis",stage="predict",n=len(x),
                          wall_s=time.perf_counter()-begin))
        if not panel["noise"]:
            np.testing.assert_allclose(oracle,y,atol=1e-9,rtol=1e-10)
        begin = time.perf_counter()
        frozen = frozen_basis(sites,z.numpy())*s+m
        costs.append(dict(protocol="shared",method="FrozenBasis",stage="predict",n=len(x),
                          wall_s=time.perf_counter()-begin))
        for protocol in TRAIN:
            base = p.numpy()*s+m
            forecasts = dict(Zero={-1:np.broadcast_to(m,base.shape)},SpectralProbe={-1:base},
                             Modal={-1:modal},KnownBasis={-1:oracle},FrozenBasis={-1:frozen})
            for method in ("Linear","DMDModal","PencilModal"):
                begin = time.perf_counter()
                pred = regressors[protocol,method](z.numpy())*s+m
                forecasts[method] = {-1:pred}
                costs.append(dict(protocol=protocol,method=method,stage="predict",n=len(x),
                                  wall_s=time.perf_counter()-begin))
            for (method,seed),(net,deploy) in bank[protocol].items():
                begin = time.perf_counter()
                with torch.inference_mode():
                    yhat = evaluate_tensor(net,xy,z,p).numpy()*s+m
                dt = time.perf_counter()-begin
                costs.append(dict(protocol=protocol,method=method,stage="predict",n=len(x),wall_s=dt))
                forecasts.setdefault(method,{})[seed] = yhat if deploy else base
                if not method.endswith("_init"):
                    forecasts.setdefault(method+"_updated",{})[seed] = yhat
                if method in ("full","full_init"):
                    with torch.inference_mode():
                        raw,meta = diagnostic(net,xy,z,p)
                    diagnostics.append(dict(protocol=protocol,**panel,method=method,seed=seed,**meta))
                    if method=="full":
                        forecasts.setdefault("full_no_gate",{})[seed] = raw*s+m
            summarize_panel(dict(protocol=protocol,**panel),forecasts,y,detailed,summary,effects)
        print("evaluated",panel,flush=True)
    write_table(out/"fits.csv",records)
    write_table(out/"scores.csv",detailed)
    write_table(out/"summary.csv",summary)
    write_table(out/"effects.csv",effects)
    write_table(out/"diagnostics.csv",diagnostics)
    dump(out/"conditioning.json",conditions)
    # Ignore volatile repeat timings once the initial benchmark has been saved.
    if not (out/"timings.csv").exists():
        write_table(out/"timings.csv",costs)
    files = {k:digest(out/k) for k in ("fits.csv","scores.csv","summary.csv","effects.csv",
             "conditioning.json","timings.csv","protocol.json","seal.json","diagnostics.csv")}
    dump(out/"audit.json",dict(files=files,script=digest(__file__),score_rows=len(detailed),
        summaries=len(summary),effects=len(effects),validation="shared basis only",
        heldout_seeds=dict(wave=970211,advection=981211),bootstrap_seed=178891,
        draws=5000,bootstrap="trajectory only, fixed fitted seeds, pointwise",
        repeated="same trajectories per family across shifts and noise",
        claim="synthetic diagnostic, no measured PDE trajectories"))
    print("Scoring seconds",round(time.perf_counter()-start,3),round(time.process_time()-cpu,3),
          "CPU seconds",flush=True)



# Separate representation test. This is a supplement added after observing
# source validation curves but before the main synthetic evaluation.
def displaced(sites,out):
    from unittest.mock import patch
    import sys
    settings = json.loads((out/"protocol.json").read_bytes())
    training = json.loads((out/"seal.json").read_bytes())
    check(training["training"]==digest(out/"protocol.json"),"source run incomplete")
    src = Path(__file__).read_bytes().split(b"# END-OF-"+b"TRAINING")[0]
    check(settings["fit_code"]==sha256(src).hexdigest(),"training change")
    check(digest(modes.__file__)==settings["files"]["modes.py"],"architecture change")
    out = out/"displaced"
    moved = MODES+np.sign(OFFSET)*.09
    config = dict(training=training["training"],spatial_basis=moved.tolist(),motion="mixed",
                  train_size=768, val_size=192, target_seeds=[1481021,1482031], count=384,
                  noise=NOISE,seeds=SEEDS, primary="full vs FrozenBasis",
                  code=digest(__file__))
    dump(out/"protocol.json",config)
    seal = digest(out/"protocol.json")
    xy = torch.as_tensor(sites,dtype=torch.long)
    # Change the simulation's spatial basis only. The network, including its
    # initial frequency bank, has no access to the displaced frequencies.
    records,details,summary,effects,diag = [],[],[],[],[]
    nets = {}
    with patch.object(sys.modules[__name__],"MODES",moved):
        tr,val = [data(sites,"mixed",split) for split in ("train","validation")]
        for seed in SEEDS:
            row = fit(sites,tr,val,"displaced","full",seed,out,seal)
            records.append({k:v for k,v in row.items() if k!="history"})
            net = make("full",seed)
            path = out/"models"/f"displaced.full.{seed}.pt"
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            nets[seed] = net.eval(), row["deploy"]
        dump(out/"seal.json",dict(training=seal,weights=[item["weights"] for item in records]))
        train_x,_,train_t = tr
        controls = {name:analytic_fit(train_x.numpy(),train_t.numpy(),name)[0] for name in
                    ("Linear","DMDModal","PencilModal")}
        for kind,target_seed in zip(KINDS,config["target_seeds"]):
            for noise in NOISE:
                panel = dict(protocol="displaced",basis="shift_009",case=kind,noise=noise)
                x,y = sample(sites,kind,"shared",noise,target_seed,384)
                z,p,m,s = normalized(sites,x)
                base = p.numpy()*s+m
                forecasts = dict(Zero={-1:np.broadcast_to(m,base.shape)},SpectralProbe={-1:base},
                                 FrozenBasis={-1:frozen_basis(sites,z.numpy())*s+m},
                                 KnownBasis={-1:known_basis(sites,"shared",x)})
                for name,fn in controls.items():
                    forecasts[name] = {-1:fn(z.numpy())*s+m}
                for seed,(net,deploy) in nets.items():
                    for name,op in (("full",net),("full_init",make("full",seed).eval())):
                        with torch.inference_mode():
                            guess = evaluate_tensor(op,xy,z,p).numpy()*s+m
                            modal,meta = diagnostic(op,xy,z,p)
                            err = first_dictionary_shift(op,z,xy,moved)
                        if name=="full":
                            forecasts.setdefault("full_updated",{})[seed] = guess
                            forecasts.setdefault("full_no_gate",{})[seed] = modal*s+m
                        forecasts.setdefault(name,{})[seed] = guess if name=="full_init" or deploy else base
                        diag.append(dict(**panel,method=name,seed=seed,**meta,
                                         frequency_rmse=err))
                summarize_panel(panel,forecasts,y,details,summary,effects)
    files = {}
    for name,rows in (("fits",records),("scores",details),("summary",summary),
                      ("effects",effects),("diagnostics",diag)):
        path = out/(name+".csv")
        write_table(path,rows)
        files[path.name] = digest(path)
    dump(out/"audit.json",dict(files=files,seal=digest(out/"seal.json"),
          primary="full vs FrozenBasis, descriptive, fixed fitted seeds",
          interpretation="coherent source and query displacement within one dictionary range"))
    print("Displaced control complete",len(records),"fits",flush=True)


def first_dictionary_shift(net,x,xy,k):
    """Measure the frozen first dictionary against its original ordering."""
    z = x-x.mean((1,2),keepdim=True)
    coords = xy.to(dtype=x.dtype)-9.5
    v = z[:,1:] - z[:,:-1]
    features = torch.cat((v.square().mean(-1),
                          (z[:,-1].unsqueeze(-1)*coords).mean(1)/5.,
                          z.square().mean((1,2))[:,None]),-1)
    move = net.adapt(features.asinh()).view(len(z),net.groups,5,2)
    freqs = net.base + .13*(net.shift + move).tanh()
    return float(np.sqrt(((freqs[:,0].numpy()-k)**2).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate","displaced"))
    parser.add_argument("--layout",type=Path,default=Path("../work/h10_data/layouts/Acoustic.json"))
    parser.add_argument("--out",type=Path,default=Path("../work/h10_synthetic_fit"))
    args = parser.parse_args()
    sites = coords(args.layout)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage=="train":
        train_models(sites,args.out)
    elif args.stage=="displaced":
        displaced(sites,args.out)
    else:
        evaluate(sites,args.out)


if __name__=="__main__":
    main()
