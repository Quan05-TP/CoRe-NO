"""Check the single-purchase service against the locked batch equations."""
import sys
import torch
from reach53.aperture import design
from reach53.budget import configure
from . import serve68 as serv,adapt68 as rule
from .grid68 import source_book


def fixture(g,n,device):
    union,ix,iy=source_book("Dispersive",g)
    # Preserve all overlap between historical address sets, including
    # translated response pairs that share some physical sensor locations.
    v=torch.randn(n,len(union),dtype=torch.double,device=device)
    x=v[:,ix.tolist()]
    y=v[:,iy[:,1].tolist()]-v[:,iy[:,0].tolist()]
    a=.3*torch.randn(n,32,6,16,dtype=torch.double,device=device)
    return x,y,a


@torch.no_grad()
def verify(device="cpu"):
    configure()
    torch.manual_seed(682171)
    for g in (14,4):
        for n in (1,3):
            def normal(*sizes):return torch.randn(*sizes,dtype=torch.double,device=device)
            x,y,a=fixture(g,n,device)
            if n>1:
                x[0]=y[0]=a[0]=0.
                x[1]*=.0001
                y[1]*=.0001
                a[1]*=.0001
            q=normal(n,3,75)
            b=normal(n,3,16)
            p=q[:,:,:27]
            prior=normal(n,3,6)
            plans=design(g)
            model=serv.Online(plans,x,y,a)
            pick,value=model.choose(p,prior)
            expected=torch.stack([rule.crossfit(plans[j],x[:,:,j],y,a[:,:,j])[0]for j in range(6)],2)
            torch.testing.assert_close(model.decide.loss,expected)
            exact=rule.design(expected,y,x[:,:,0,:27],p,prior)[0][0]
            torch.testing.assert_close(value,exact)
            assert torch.equal(pick,exact.argmax(-1))
            torch.testing.assert_close(value[:,:1],model.choose(p[:,:1],prior[:,:1])[1])
            for j,plan in enumerate(plans):
                est=model.read(j,q,b)
                bank=rule.Bank(x[:,:,j],plan)
                ref=rule.evaluate(bank,q,y,a[:,:,j],b,False)[rule.PRIMARY]
                torch.testing.assert_close(est,ref)
                torch.testing.assert_close(est.mean(-1),b.mean(-1))
                torch.testing.assert_close(est[:,:1],model.read(j,q[:,:1],b[:,:1]))
                if n>1:torch.testing.assert_close(est[0],b[0])
            try:model.read(-1,q,b)
            except ValueError:pass
            else:raise AssertionError("illegal action accepted")
            print("cached equivalent",g,n,flush=True)


if __name__=="__main__":verify(sys.argv[1]if len(sys.argv)>1 else "cpu")
