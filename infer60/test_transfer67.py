"""Synthetic invariants for H67. No acquisition or target files needed."""
import numpy as np
import torch
from reach53.aperture import GAPS,design
from reach53.budget import configure
from . import transfer67 as t,probe67 as q,select67 as s,layer67 as a
from .grid67 import layout,plans
from .decision import TAIL
from .orders import initial


def theory():
    assert len(t.FAMILY)==t.COUNT==75
    for panel,g in plans():
        edge={"Channel":16,"Source":12}.get(panel)
        mats,meta,prior=t._catalog(g,edge)
        probe=q.choose(g,edge)
        np.testing.assert_allclose(mats.sum(-1),0,atol=3.e-5)
        for j,z in enumerate(layout(panel,g)):
            faces=t.challenges(z)
            b=mats[j,:,16:].reshape(t.COUNT,4,2,75)
            for side,(train,test)in enumerate(faces):
                hidden=np.setdiff1d(np.arange(75),train)
                np.testing.assert_array_equal((b[:,side]+test)[:,:,hidden],np.zeros((75,2,len(hidden))))
            from_all=mats[j,:,:16]
            np.testing.assert_allclose(from_all.sum(1),0.,atol=2.e-5)
            # Compare a single arbitrary 16-vector to a different implementation:
            # solve the augmented kriging system with a free scalar trend.
            i=(7*j+g)%75
            k=t.kernels(np.vstack([z,t.TARGET]))[i]
            gram=k[:75,:75]+t.NUGGET*np.eye(75)
            u=np.ones((75,1))
            dual=np.linalg.solve(np.block([[gram,u],[u.T,np.zeros((1,1))]]),
               np.vstack([k[:75,75:]@t.READ.T,np.zeros((1,16))]))[:-1]
            np.testing.assert_allclose(dual.T,from_all[i],atol=1.e-6)
            # Posterior trace improvement from two linear sketches may not
            # exceed that from observing all 48 new measurements.
            v=probe["var"].astype("d")
            cross=probe["xy"][j].astype("d")
            gain=(cross@np.linalg.inv(probe["xx"][j].astype("d"))*cross).sum(2).mean(1)
            assert (gain>=0.).all() and (gain<=v*(1.-probe["full"][j])+5.e-7).all()
        print("geometry",panel,g,"ok",flush=True)


def exercise(device):
    torch.manual_seed(16457)
    n=18
    p=torch.randn(n,77,device=device)
    p[:,75]=torch.arange(n,device=device)
    p[:,76]=1.
    p[0,:75]=0.
    p[1,:75]=1.
    p[2,:75]=p[2,:75]*1.e-6+1.
    x=torch.cat((p[:,:27],(p[:,75:76]//6),p[:,76:77]),1)
    assert x.shape[1]==29
    z=torch.randn(n,a.WIDTH,device=device)
    z[:,:29]=x
    z[:,TAIL-6:TAIL].abs_()
    z[:,-1].abs_()
    y=torch.randn(n,16,device=device)
    for name in s.TRAIN:
        model=s.operator(name).to(device)
        loss=model.paired_loss(torch.cat((p,y),1))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(v.grad).all() for v in model.parameters()if v.grad is not None)
        with torch.no_grad():
            out=model(p)
            path=model.path(p)
            assert out.shape==(n,16) and torch.isfinite(out).all()
            assert torch.isfinite(s.explain(path)).all()
            torch.testing.assert_close(path["prob"].sum(1),torch.ones(n,device=device))
            if name=="NoAnisotropy":assert not path["prob"][:,:72].any()
            if name=="NoVelocity":
                assert not path["prob"][:,[j for j,r in enumerate(t.FAMILY)if r[2]]].any()
            if name=="NoCorrection":assert not path["weights"][:,-1].any()
            if name==s.PRIMARY:
                u=p.clone()
                u[:,0:75]*=-2.
                torch.testing.assert_close(model(u),-2.*out,atol=3.e-5,rtol=3.e-4)
                torch.testing.assert_close(out,torch.cat([model(b)for b in p.split(7)]),atol=3.e-5,rtol=3.e-4)
                model.geometry(14,16)
                assert torch.isfinite(model(p)).all()
                model.geometry(14,None)
                torch.testing.assert_close(out,model(p))
        print("reader",name,"ok",flush=True)
    for name in a.LEARN:
        model=a.factory(name).to(device)
        loss=a.objective(model,z)
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all()for v in model.parameters()if v.grad is not None)
        with torch.no_grad():
            score,aux=model.scores(x)
            assert score.shape==(n,6) and torch.isfinite(score).all()and torch.isfinite(aux).all()
            if name==a.PRIMARY:
                cost=a.certificate(aux,model.book)
                torch.testing.assert_close(cost[:,:6]-cost[:,6:12],score,atol=2.e-5,rtol=2.e-5)
                pred=model.look(x)
                assert pred.shape==(n,6,10) and torch.isfinite(pred).all()
                assert pred[:,:,0].min()>=0. and pred[:,:,0].max()<=1.
                model.geometry(14,16)
                assert torch.isfinite(model.look(x)).all()
                model.geometry(14,None)
                torch.testing.assert_close(pred,model.look(x))
        print("pilot",name,"ok",flush=True)


if __name__=="__main__":
    configure()
    theory()
    exercise("cuda"if torch.cuda.is_available()else"cpu")
    print("tests passed",flush=True)
