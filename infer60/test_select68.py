import sys,torch
from .select68 import *
from .match68 import REFERENCE


def test(device="cpu"):
    torch.manual_seed(631234)
    assert not set(TRAIN).intersection(REFERENCE)
    z=torch.randn((18,93),device=device)
    z[:,75]=torch.arange(18,device=device)
    z[:,76]=1.
    z[-1,:75]=0.
    for name in TRAIN:
        model=operator(name).to(device)
        with torch.no_grad():
            a=z[:,:77]
            q=model.path(a)
            assert explain(q).shape==(18,len(CHANNELS))
            assert torch.isfinite(explain(q)).all()
            r=model(a)
            b=a.clone()
            b[:,:75]*=-1.
            torch.testing.assert_close(r,-model(b),atol=3.e-6,rtol=1.e-5)
            torch.testing.assert_close(r[-1],torch.zeros_like(r[-1]))
            torch.testing.assert_close(r[:7],model(a[:7]),atol=4.e-6,rtol=1.e-4)
            if name=="RadialScore":
                torch.testing.assert_close(q["step"],tangent(q["step"],q["a"]),atol=5.e-6,rtol=1.e-5)
            if name=="NoVectorStep":
                torch.testing.assert_close(r,model.h53(a),atol=5.e-6,rtol=1.e-5)
            assert (norm(q["grad"])<=1.).all()
        loss=model.paired_loss(z)
        loss.backward()
        assert torch.isfinite(loss)
        for k,p in model.named_parameters():assert p.grad is not None and p.grad.isfinite().all(),k
        print("pass",name,float(loss))


if __name__=="__main__":test(sys.argv[1]if len(sys.argv)>1 else "cpu")
