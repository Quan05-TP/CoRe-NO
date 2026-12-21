"""Run complete held-out inference without any response labels."""
import sys
import time
from pathlib import Path
import json
import torch
import numpy as np
from . import train,inputs,scale,calibrate
from .inputs import fold,sha,save,LAYOUTS,TASKS
from evolve import panel
from pathway import hybrid
from transit import model
from latent import fit as early

def label(job):
    return job[2]+str(job[3])+("Half" if job[4]==192 else "")


def jobs(t,layout):
    return [j for j in train.plan() if j[:2]==(fold(t),layout)]


def check(path,k,slot,cap):
    r=json.loads(path.with_suffix(".json").read_bytes())
    if (r["seed"]!=slot or r["arm"]!=k or r["sha256"]!=sha(path)
        or not 0<r["seconds"]<=r["cap_seconds"]==cap or len(r["checks"])!=8
        or "A800" not in r["device"]):
        raise ValueError("invalid receipt "+str(path))
    return r


def load(m,path):
    m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return m.cuda().eval()


def history(root,t,slot):
    for cap in scale.CAPS:
        for arm in scale.ARMS:
            yield "H9"+arm+str(cap),root/f"scale{cap}",model.build,arm,cap
    older=root.resolve().parent.parent
    yield "DelayRoute",older/"path8/hybrid",hybrid.build,"Route",12
    yield "Mixer",older/"latent3/models",early.build,"Mixer",12


def prior_grid(x,xy):
    z,_=train.unpack(x)
    grid=x.new_zeros((len(x),5,20,20))
    grid[:,:,torch.as_tensor(inputs.mask(xy),device=x.device)]=z
    return grid


@torch.no_grad()
def run_case(root,t,where,slot):
    b=fold(t)
    with np.load(root/"test"/f"{t}.{where}.npz") as a:
        x=torch.as_tensor(a["x"],device="cuda")
        xy=a["xy"]
        mu,sd=a["mu"],a["sd"]
    with np.load(root/"cache"/f"{b}.{where}.npz") as a:
        if not np.array_equal(xy,a["xy"]):
            raise ValueError("wrong layout")
        cal=torch.as_tensor(a["cal"],device="cuda")
        target=a["cal_y"]
    z,initial=train.unpack(x)
    pred,metrics,risk={},{},{}
    def store(name,values):
        out=values.cpu().numpy().astype("f8")*sd+mu
        if name in pred or out.shape!=(64,2,100) or not np.isfinite(out).all():
            raise ValueError("bad forecast "+name)
        pred[name]=out
    for job in jobs(t,where):
        name=label(job)
        pt=root/"models"/(train.key(job,slot)+".pt")
        r=check(pt,job[2],slot,job[3])
        if r["job"]!=list(job) or r["pins"]!=train.pins(root,job):
            raise ValueError("changed inputs")
        m=load(train.Learner(job[2],xy),pt)
        m(x)
        torch.cuda.synchronize()
        begin=time.perf_counter()
        updated=m(x)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-begin
        selected=r["selected_step"]!=0
        action=updated if selected else initial
        store(name,action)
        if job[2]=="full":
            store(name+"Updated",updated)
        metrics[name]=dict(weight=r["sha256"],selected=selected,seconds=elapsed)
        if name=="full48":
            # A fallback is the standalone prior. Keep a constant normalized
            # scale on fallback, never attribute rejected risk scores to it.
            a0,a1=train.unpack(cal)
            cp=m(cal) if selected else a1
            diag=m.op.diagnostics(z,m.xy,initial)
            cs=m.op.diagnostics(a0,m.xy,a1)["motion_scale"] if selected else torch.ones_like(a1[:,0])
            ts=diag["motion_scale"] if selected else torch.ones_like(initial[:,0])
            standard=np.ones((64,100))*sd[:,0]
            raw=cp.cpu().numpy().astype("f8")
            for method,cscale,qscale in [("modal",cs.cpu().numpy(),ts.cpu().numpy()*sd[:,0]),
                                          ("constant",np.ones((48,100)),standard)]:
                ratios=calibrate.residual_ratio(raw,target,cscale)
                for scope,width in calibrate.radii(ratios,qscale).items():
                    risk[method+"_"+scope]=width
            risk["used_update"]=np.array(int(selected))
            for k in ("motion_unresolved","noise_gain","spread","gate","mismatch"):
                risk["trained_"+k]=diag[k].cpu().numpy()
            # Keep the last frame fixed, reverse earlier history and recompute
            # both the forecast and its analytic starting point.
            zz=z[:,[3,2,1,0,4]]
            grid=prior_grid(x,xy).cpu().numpy()[:,[3,2,1,0,4]]
            with inputs.layout(xy):
                p=inputs.physical.predict(grid)["SpectralProbe"]
            p=torch.as_tensor(p,device=x.device,dtype=x.dtype)
            store("Reversed",m.op(zz,m.xy,p)[0] if selected else p)
    if where=="H9":
        q=prior_grid(x,xy)
        for name,folder,builder,arm,cap in history(root,t,slot):
            path=folder/f"{b}.{arm}.{slot}.pt"
            r=check(path,arm,slot,cap)
            if r["task"]!=b:
                raise ValueError("fold")
            m=load(builder(arm,panel.MASK),path)
            selected=bool(r.get("selected_step",1))
            updated=m(q)
            if name.startswith("H9"):
                store(name+"Updated",updated)
            if not selected:
                torch.manual_seed(slot)
                m=builder(arm,panel.MASK).cuda().eval()
            store(name,m(q) if not selected else updated)
            metrics[name]=dict(weight=r["sha256"],selected=selected)
    path=root/"pred"/f"{t}.{where}.{slot}.npz"
    save(path,**pred)
    save(root/"risk"/path.name,**risk)
    path.with_suffix(".json").write_text(json.dumps(dict(arms=metrics,pin=sha(path),
          risk=sha(root/"risk"/path.name),input=sha(root/"test"/f"{t}.{where}.npz")),sort_keys=True))
    print("inferred",path.name,len(pred),flush=True)


if __name__=="__main__":
    root,slot=Path(sys.argv[1]),int(sys.argv[2])
    train.setup(slot)
    for task in TASKS:
        for where in LAYOUTS:
            run_case(root,task,where,slot)
    print("INFER COMPLETE",slot,flush=True)
