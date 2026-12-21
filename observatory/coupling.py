"""Fixed-update paired test of a query-specific transition between modes."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from . import early, inputs, train, modes
from .inputs import sha

ARMS = ("block","coupled")


def transition(state, pole, enable):
    """Fit row-vector dynamics from four transitions of five mode pairs."""
    a, b = pole.unbind(-1)
    rotation = torch.stack([a,b,-b,a],-1).unflatten(-1,(2,2))
    eye = torch.eye(5,device=a.device,dtype=a.dtype)
    base = (rotation.unsqueeze(-2) * eye[:,None,:,None]).flatten(-2).flatten(-3,-2)
    z = state.flatten(-2)
    x, y = z[..., :-1,:], z[...,1:,:]
    xt = x.transpose(-1,-2)
    gamma = .05 + .25*x.square().sum((-2,-1),keepdim=True)
    # Positive definite, condition number <= 5. No host sync.
    i = torch.eye(4,dtype=a.dtype,device=a.device)
    gram = x @ xt + gamma*i
    inv = i / gram.abs().sum(-1,keepdim=True).amax(-2,keepdim=True)
    for _ in range(8):
        inv = inv @ (2*i - gram @ inv)
    update = (xt @ inv) @ (y - x @ base)
    mask = 1 - eye.repeat_interleave(2,0).repeat_interleave(2,1)
    off = update*mask
    size = (off.square().sum((-2,-1),keepdim=True)+1.e-12).sqrt()
    return base + float(enable)*off/(1+4*size)


class Mixed(modes.ModalOperator):
    def __init__(self, enable):
        super().__init__("full")
        self.enable = enable

    def forward(self, x, xy, prior):
        mean = x.mean((1,2),keepdim=True)
        z = x - mean
        h, d = self._basis(z,xy)
        w = modes._inverse(h, .16+.65*self.ridge.sigmoid(), self.eye)
        state = (z[:,None] @ w.transpose(-1,-2)).unflatten(-1,(5,2))
        default = torch.stack((self.phase.cos(),self.phase.sin()),-1)
        default = default*(.4+.59*self.decay.sigmoid()).unsqueeze(-1)
        penalty = (.005+.18*self.precision.sigmoid()).unsqueeze(-1)
        pole = modes._fit_pole(state,default,penalty)
        matrix = transition(state,pole,self.enable)
        traj = state.flatten(-2)
        temporal = traj[:,:,:-1] @ matrix
        fit = (temporal-traj[:,:,1:]).square().mean((2,3))
        rec = traj @ h.transpose(-1,-2) - z[:,None]
        residual = rec.square().mean((2,3))
        motion = (rec[:,:,1:]-rec[:,:,:-1]).square().mean((2,3))
        activity = (x[:,1:]-x[:,:-1]).square().mean((1,2))
        power = traj.square().mean((2,3))
        err = motion/(.01+activity[:,None])
        features = torch.stack((fit/(.01+power),power,residual,err,pole[...,0].mean(-1),
                                pole[...,1].abs().mean(-1),activity[:,None].expand_as(power)),-1)
        logits = self.mix(features.asinh()).squeeze(-1)+self.prob-residual-.5*err
        weights = logits.softmax(1)
        first = d @ matrix.transpose(-1,-2)
        readout = torch.stack((first,first @ matrix.transpose(-1,-2)),2)
        path = (readout.flatten(2,3) @ w).unflatten(2,(2,100))
        forecast = (path @ z[:,None,None,-1,:,None]).squeeze(-1)
        wgt = weights[:,:,None,None]
        modal = (wgt*forecast).sum(1)+mean
        variance = (wgt*(forecast-(modal-mean)[:,None]).square()).sum(1)
        noise = path.square().sum(-1)+(1-path.sum(-1).square())/75
        noise2 = (wgt*noise).sum(1)
        dp = path[:,:,1]-path[:,:,0]
        dnoise2 = (weights[:,:,None]*(dp.square().sum(-1)-dp.sum(-1).square()/75)).sum(1)
        unresolved = readout-(path.flatten(2,3) @ h).unflatten(2,(2,100))
        def ratio(a,b):
            return a.square().sum(-1)/(1.e-5+b.square().sum(-1))
        missing = (wgt*ratio(unresolved,readout)).sum(1)
        dm2 = ratio(unresolved[:,:,1]-unresolved[:,:,0],readout[:,:,1]-readout[:,:,0])
        dmissing = (weights[:,:,None]*dm2).sum(1)
        diff = modal[:,1]-modal[:,0]
        dv = forecast[:,:,1]-forecast[:,:,0]
        dvar = (weights[:,:,None]*(dv-diff[:,None]).square()).sum(1)
        mismatch = (weights*residual).sum(1)
        vel = (.001+activity).sqrt()[:,None]
        scale = (.0001+dvar+.0025*dnoise2+.05*(mismatch[:,None]+dmissing)*vel.square()).sqrt()
        mid0, diff0 = prior.mean(1), prior[:,1]-prior[:,0]
        dm, dd = modal.mean(1)-mid0, diff-diff0
        risk = torch.stack(((variance+1.e-8).sqrt().mean(1),(noise2+1.e-8).sqrt().mean(1),
                            missing.mean(1),scale/vel,(dnoise2+1.e-8).sqrt(),dmissing),-1)
        feats = torch.stack((dm.abs(),dd.abs()/vel,(mid0-mean[:,0]).abs(),diff0.abs()/vel,
                             vel.expand_as(dm),mismatch[:,None].expand_as(dm)),-1)
        adj = self.trust(torch.cat((feats,risk),-1).asinh())
        penalty = torch.stack((risk[...,:3].sum(-1),risk[...,3:].sum(-1)),-1)
        gate = (adj-.6*penalty).sigmoid()
        mid = mid0 + gate[...,0]*dm
        delta = diff0 + gate[...,1]*dd
        return torch.stack((mid-.5*delta,mid+.5*delta),1), scale


class Learner(torch.nn.Module):
    def __init__(self,arm,xy):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.register_buffer("xy",torch.as_tensor(xy,dtype=torch.long))
        self.op = Mixed(arm=="coupled")

    def forward(self,x):
        z,p = train.unpack(x)
        return self.op(z,self.xy,p)[0]


def contracts(root):
    return {**early.contracts(root), "coupling.py":sha(__file__),
            "COUPLING.md":sha(Path(__file__).with_name("COUPLING.md"))}


def cases():
    for layout in train.MAIN:
        for t in inputs.FOLDS:
            for seed in range(8):
                for arm in ARMS:
                    yield t,layout,seed,arm


def run(root):
    dest = root/"coupling"
    dest.mkdir(exist_ok=True)
    lock = contracts(root)
    fp = dest/"protocol.json"
    if fp.exists() and json.loads(fp.read_bytes()) != lock:
        raise ValueError("inputs changed")
    fp.write_text(json.dumps(lock,sort_keys=True))
    files = {fp.name:sha(fp)}
    last = None
    for i,job in enumerate(cases(),1):
        t,layout,seed,arm = job
        p = dest/(".".join(map(str,job))+".npz")
        r = p.with_suffix(".json")
        if not r.exists():
            if last != (t,layout):
                with np.load(root/"cache"/f"{t}.{layout}.npz") as a:
                    xy = a["xy"]
                    arrays = [torch.as_tensor(a[k],device="cuda") for k in ("x","y","v","w")]
                queries = {}
                last = (t,layout)
            with patch.object(early,"Control",Learner):
                m,state,info = early.fit(arm,xy,*arrays,seed)
            if not queries:
                queries = {task:early.make_query(root, task, xy)
                           for task in inputs.TASKS if inputs.fold(task)==t}
            inputs.save(p,**early.predict(m,state,queries))
            info.update(job=job,pin=sha(p),inputs=files[fp.name],gpu=torch.cuda.get_device_name())
            tmp = r.with_suffix(".part")
            tmp.write_text(json.dumps(info,allow_nan=False))
            tmp.replace(r)
            print(i,*job,info["selected"],round(info["seconds"],3),flush=True)
        meta = json.loads(r.read_bytes())
        if (meta["job"]!=list(job) or meta["inputs"]!=files[fp.name] or meta["pin"]!=sha(p)
                or meta["selected"]!=(0,*early.STEPS)[np.argmin(meta["history"])]):
            raise ValueError(p)
        files[p.name],files[r.name] = meta["pin"],sha(r)
    if len(files)!=193 or contracts(root)!=lock:
        raise ValueError("inventory")
    seal = dest/"seal.json"
    seal.write_text(json.dumps(files,sort_keys=True))
    print("sealed",sha(seal),flush=True)


if __name__=="__main__":
    train.setup(0)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
