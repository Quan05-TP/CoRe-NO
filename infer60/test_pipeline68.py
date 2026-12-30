"""Synthetic-only pricing and isolation tests for H68. No target file access."""
import sys
import numpy as np
import torch
from reach53.budget import configure
from reach53.horizon_forecast import references
from . import ledger68 as reg,orders68 as o,forecast68 as f,support68 as s,adapt68 as a
from . import layer68,probe67,select68
from .orders import initial


def verify(device="cpu"):
    configure()
    rng=np.random.default_rng(675654)
    torch.manual_seed(95624)
    assert len(s.READOUT)==len(set(s.READOUT)) and len(s.EXPOSURES)==len(set(s.EXPOSURES))
    assert len(reg.MODEL)==93 and len(reg.STRATEGY)==46
    print("sizes",len(s.READOUT),len(s.EXPOSURES),len(a.METHODS),flush=True)
    for p,g in (("Dispersive",14),("Shock",14),("Cavity",4)):
        # Only public addresses and generated random values.
        b=3
        step=4
        x=rng.normal(size=(b,32,6,75)).astype("f")
        x[:,:,:,:27]=x[:,:,:1,:27]
        y=rng.normal(size=(b,32,16))
        x[0]=0.
        packed,scale=s.make_support(x,g)
        np.testing.assert_allclose(packed[:,:,:75]*scale,x.reshape(-1,6,75))
        z=reg.layout(p,g)
        v=rng.normal(size=(b,step,75))
        anc={k:rng.normal(size=(b,32,16))for k in a.ANCHORS}
        paid={k:rng.normal(size=(b,step,16))for k in a.ANCHORS}
        act=3
        raw,detail,stats=f.rollout(z[act],x[:,:,act],y,v,anc,paid,device=device,batch=2)
        assert raw.shape==(b,step,len(a.METHODS),16)
        assert np.isfinite(raw).all() and np.isfinite(detail).all()
        # Every method on a common anchor has to agree with its own isolated fit.
        for k in a.ANCHORS:
            use=a.PRIMARY if k==reg.PRIMARY else "Screen"+k
            tx=lambda v:s.tt(v,device)
            q=a.evaluate(a.Bank(tx(x[:,:,act]),z[act]),tx(v),tx(y),tx(anc[k]),tx(paid[k]),False)
            np.testing.assert_allclose(raw[:,:,a.METHODS.index(use)],q[a.PRIMARY].cpu().numpy(),
                   rtol=1.e-8,atol=1.e-8)
        refs=references(v[1].astype("d"),z[act])
        assert tuple(refs)==reg.ORIGINAL_LINEAR
        print("independent adapters",p,g,"ok",flush=True)
    with torch.no_grad():
        pilot=rng.normal(size=(29,27)).astype("f")
        pilot[0]=0.
        g=14
        x=torch.tensor(initial(pilot,g),device=device)
        models={name:layer68.factory(name).to(device).eval()for name in reg.LEARN}
        for net in models.values():
            if callable(getattr(net,"geometry",None)):net.geometry(g,reg.edge("Dispersive"))
        calc=probe67.Projection().double().cpu()
        calc.geometry(g,reg.edge("Dispersive"))
        prior=torch.arange(3,device=device)
        picks,benefit,timing=o.choose(models,prior,x)
        sources=o.constructs(g,device)
        references0,_=o.analytic(pilot,g,sources,device)
        votes=calc(x.cpu().double())[:,:,:3].argmax(1).cpu().numpy()
        all_decisions=np.column_stack([picks,references0,votes])
        assert all_decisions.shape==(29,46) and np.isfinite(benefit).all()
        assert all_decisions.min()>=0 and all_decisions.max()<6
        v=rng.normal(size=(29,6,77)).astype("f")
        v[:,:,:27]=pilot[:,None]
        v[:,:,75]=12+np.arange(6)
        v[:,:,76]=1.
        x=torch.tensor(v,device=device)
        net=select68.operator(reg.PRIMARY).eval().to(device)
        r=f.runnet(net,x)
        assert torch.isfinite(f.diagnostic(net,x,r)).all()
        paid=x[torch.arange(29),picks[:,0]]
        torch.testing.assert_close(net(paid),r[torch.arange(29),picks[:,0]],atol=4.e-5,rtol=3.e-5)
    print("synthetic potential prediction and order replay passed",flush=True)


if __name__=="__main__":verify(sys.argv[1]if len(sys.argv)>1 else "cpu")
