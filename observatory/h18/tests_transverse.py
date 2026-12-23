"""Building-block, parity, and orientation checks of the unsplit update."""
import unittest
import torch
from . import transverse as T

class TestTransverse(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2331229)
        torch.set_num_threads(1)
        self.p,self.u,self.v,r=torch.randn(4,3,18,18,dtype=torch.float64)
        self.z=r.abs()+3.

    def test_interior(self):
        # Suppress the vector projection and restrict the comparison to
        # points with identical exterior conditions for both sweeps.
        p,z=self.p,self.z
        for kind in ("sides","duct"):
            for ax,w in enumerate((self.u,self.v),1):
                g,h=T.riemann.reference(p,w,z,ax,.15,kind=="sides")
                x,c,a=T.flux(p,w,z,ax,.15,kind,False)
                ix=[slice(None)]*3
                if ax==1 or kind=="duct":ix[ax]=slice(1,-1)
                for b,q in ((g,p-x+c),(h,w+a)):
                    torch.testing.assert_close(b[tuple(ix)],q[tuple(ix)],rtol=1.e-11,atol=1.e-11)

    def test_reflect(self):
        n=self.p.size(1)
        p,u,v,z=self.p,self.u,self.v,self.z
        for k,expected in ((-2,-u[:,1]),(-1,-u[:,0]),(1,-u[:,-1]),(2,-u[:,-2])):
            a=T.ghosts(u,1,k,"sides",True)
            torch.testing.assert_close(a[:,0 if k<0 else -1],expected)
        a,b,c=T.joint(p,u,v,z,.13,kind="sides")
        flip=lambda w:w.flip(1)
        rev=T.joint(flip(p),-flip(u),flip(v),flip(z),.13,kind="sides")
        for x,y in zip((flip(a),-flip(b),flip(c)),rev):
            torch.testing.assert_close(x,y)

    def test_reciprocal(self):
        for z in (self.z,torch.full_like(self.p,3.6),self.z+1.e3*(self.z>=4.)):
            a,b,c=T.joint(self.p,self.u,self.v,z,.2)
            d,e,f=T.joint(self.p.mT,self.v.mT,self.u.mT,z.mT,.2)
            for w,x in ((a,d),(b,f),(c,e)):torch.testing.assert_close(w,x.mT)

    def test_scatter(self):
        # Apply each transverse flux to the two neighboring cells in
        # opposite directions. Compare with the gathered implementation.
        z=self.z
        p=self.p
        dx=.1
        f=T.corner(p,z,1,dx)
        out=torch.zeros((2,*z.shape),dtype=p.dtype)
        for j in range(-1,z.size(1)+1):
            i=min(max(0,j),z.size(1)-1)
            for k in (-1,1):
                nb=j+k
                adj=max(0,min(nb,z.size(1)-1))
                w=4*p[:,i]/(z[:,i]+z[:,adj])
                flux=torch.stack([w*k,w/z[:,adj]])*.5*dx
                if 0<=j<z.size(1):out[:,:,j]+=k*flux
                if 0<=nb<z.size(1):out[:,:,nb]-=k*flux
        torch.testing.assert_close(torch.stack(f),out)

    def test_constant(self):
        p=torch.ones_like(self.p)
        u=torch.zeros_like(p)
        for f in (T.joint,T.split):
            a=f(p,u,u,self.z,.1)
            for y,x in zip(a,(p,u,u)):torch.testing.assert_close(y,x)

    def test_1d_reduction(self):
        for kind in ("sides","duct"):
            p,z,u=[q[:,:,:1].expand_as(q)for q in (self.p,self.z,self.u)]
            v=torch.zeros_like(p)
            a=T.joint(p,u,v,z,.15,kind)
            b=T.split(p,u,v,z,.15,kind)
            for y,x in zip(a,b):torch.testing.assert_close(y,x)

if __name__=="__main__":unittest.main()
