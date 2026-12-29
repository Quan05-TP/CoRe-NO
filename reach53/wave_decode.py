"""Give the correct measurements to each reader, without the true sign."""
from pathlib import Path
import sys
import numpy as np
import torch
from .wave_support import GAPS, CORE, SCALE, build, examples, design, COMMON, NAMES, CLOCKS
from .gradient_train import reader
from .horizon_reduce import rows
from .horizon_report import grouped, table
from . import archive as ar
from .budget import configure
from .evaluate import await_fit

NETS = ("Gradient","NoReject","Origin","RawPlane","NoRadius","FixedPoint","MaskedFNO",
        "DeepONet","Senseiver","SHRED","OddGraph","MeanShell")


def decode(g):
    # Pilot -> integer coefficients -> template in the public codebook.
    bg,pulse,y,idx,pilot,code = examples(g,"aligned")
    plan = design(g)
    x = plan[0,:COMMON]
    pars = np.linalg.lstsq(x,pilot.T/SCALE,rcond=None)[0].T
    np.testing.assert_allclose(pars,np.rint(pars),atol=1.e-10)
    known = {(q["a"],q["b"],-q["c"]):q for q in code}
    assert len(known)==len(code)
    template = [known[tuple(v)] for v in np.rint(pars).astype(int)]
    act = np.array([NAMES.index(q["option"]) for q in template])
    assert (act==idx).all()
    loc = plan[act]
    p = np.rint(pars).astype(int)
    d = np.array([q["d"]for q in template])
    position = p[:,:2] @ np.asarray(CORE).T
    est = (position==d[:,None]).astype(float)-(position-p[:,2:3]==d[:,None])
    est -= est.mean(1,keepdims=True)
    assert np.array_equal(est,y)
    packet = []
    for sign in (1,-1):
        obs = (bg+sign*pulse)[np.arange(len(y)),act].astype(np.float32)
        resid = obs-SCALE*np.einsum("ijk,ik->ij",loc,p)
        assert (resid[:,:COMMON]==0).all()
        # Only paid values after selecting the plan are used to decode the sign.
        recovered = np.sign(resid[:,COMMON:].sum(1))
        assert np.array_equal(est*recovered[:,None],sign*y)
        packet.append(np.column_stack((obs,6*GAPS.index(g)+act,np.ones(len(y)))).astype("f"))
    return np.vstack(packet),y


def measure(v,y):
    z = v.astype(float)
    z -= z.mean(1,keepdims=True)
    a,b = np.split(z,2)
    norm = lambda x:np.linalg.norm(x,axis=1)
    avg = lambda x:norm(x).sum()/norm(y).sum()
    signed = (a-b)/2
    dot = (signed*y).sum(1)
    return dict(error=.5*(avg(a-y)+avg(b+y)),odd_error=avg(signed-y),
                amplitude=avg(signed),offset=avg(.5*(a+b)),
                positive=(dot>0.).mean(),zero=(dot==0.).mean())


@torch.no_grad()
def run(root,out,slot,sha):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    assert ar.stamp(root/"pulse59a/proof.json")==sha
    cases = {g:decode(g) for g in GAPS}
    data=[]
    for tick in CLOCKS:
        for name in NETS:
            net,_ = reader(root,name,slot,tick)
            for g,(packet,y) in cases.items():
                v = net(torch.from_numpy(packet).cuda()).cpu().numpy()
                assert v.shape==(2*len(y),16) and np.isfinite(v).all()
                data.append(dict(slot=slot,clock=tick,gap=g,reader=name,**measure(v,y)))
    rows(out/f"slot{slot}.csv",data)
    print("end",slot,flush=True)


def collect(root,out,sha):
    assert ar.stamp(root/"pulse59a/proof.json")==sha
    data=[]
    for j in range(8):
        await_fit(out/f"lane{j}.log",j,timeout=510)
        data+=table(out,f"slot{j}")
    assert len(data)==len(NETS)*2*8*3
    stats=[]
    for label, part in grouped(data,("clock","gap","reader")):
        assert sorted(int(v["slot"])for v in part)==list(range(8))
        vals={k:np.mean([float(v[k])for v in part])for k in
              ("error","odd_error","amplitude","offset","positive","zero")}
        stats.append(dict(**label,**vals))
    rows(out/"summary.csv",stats)
    rows(out/"costs.csv",data)
    ar.put(out/"proof.json",dict(parent=sha, files={k:ar.stamp(out/(k+".csv"))for k in ("costs","summary")}))
    print("complete",len(stats),ar.stamp(out/"proof.json"),flush=True)


if __name__=="__main__":
    path=Path(sys.argv[1])
    out=path/"known59a"
    if sys.argv[2]=="collect":
        collect(path,out,sys.argv[3])
    else:
        run(path,out,int(sys.argv[2]),sys.argv[3])
