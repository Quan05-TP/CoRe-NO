import unittest
from .array_plan import *
from .array_reader import ArrayReader,ARMS,objective,mixed,DECIDE
from .array_bend import Switch,select,outcomes,fixed,gain_components,objective as criterion
from .budget import configure


class ArrayTest(unittest.TestCase):
    def setUp(self):
        configure()
        torch.manual_seed(9163)
        self.pool=torch.cat([analytic(g,5181+g,21,7,"cpu") for g in GAPS])

    def test_geometry(self):
        for g in GAPS:
            q=table(g)
            self.assertEqual(len({frozenset(tuple(p)for p in a) for a in q}),K)
            for a in q:
                self.assertEqual(len(set(tuple(p)for p in a)),75)
                self.assertFalse(set(map(tuple,a[:,:2]))&set(CORE))
                self.assertTrue((np.max(abs(a[:,:2]+.5),1)>=1.5+g).all())
                self.assertTrue(a[:,2].max()==0 and a[:,2].min()>=-6)
            # Compare an exact field with a unique value per available request.
            yy=np.asarray(mesh()[0][GAPS.index(g)])
            vals=100*yy[:,0]+yy[:,1]
            hist=torch.tensor(np.arange(-6,1)[:,None]*10000+vals)[None]
            c,z=sample(hist,g)
            raw=q[:,:,0]*100+q[:,:,1]+q[:,:,2]*10000
            np.testing.assert_array_equal(c.numpy()[0],raw[0,:48])
            np.testing.assert_array_equal(z.numpy()[0],raw[:,48:])

    def test_separation(self):
        p=self.pool
        x=public(p)
        q=p.clone()
        q[:,50:]=-11.5
        self.assertTrue(torch.equal(x,public(q)))
        chosen=torch.arange(len(x))%K
        packet=pay(p,chosen)
        for i,j in enumerate(chosen):
            q[i,50+27*j:77+27*j]=p[i,50+27*j:77+27*j]
        torch.testing.assert_close(packet,pay(q,chosen))
        with self.assertRaises(AssertionError):Switch("Bend")(p)

    def test_gain_identity(self):
        g=torch.Generator().manual_seed(5292)
        z=torch.randn(97,K,16,generator=g,dtype=torch.float64)
        a,b=z[:,0].clone(),z[:,1].clone()
        a[:12]=b[:12]
        a[12:17]=b[12:17]+1.
        # Force centered zero exactly, too.
        b[17:25]=0.
        a[17:25]=1.
        u,v,w,r=gain_components(a,b,z)
        self.assertGreaterEqual(v.min().item(),-1.e-13)
        self.assertLessEqual((v-2*w).max().item(),1.e-13)
        torch.testing.assert_close(u-v,r)
        torch.testing.assert_close(r,mixed((a-b)[:,None])-mixed(a[:,None]-z))
        self.assertTrue((r[:12]<=0.).all())

    def test_unrevealed_model_and_scale(self):
        data=observe(self.pool,5158)
        p=data[:,:78]
        inp=torch.cat([p[:,:48],p[:,75:77]],1)
        u=p.clone()
        u[:,:75]*=-2.
        for k in ARMS:
            net=ArrayReader(k)
            y=net(p)
            torch.testing.assert_close(net(u),-2*y,rtol=3.e-4,atol=3.e-6)
            if k=="Silent":torch.testing.assert_close(y,net(inp))
            obj=objective(net,data,.36)
            obj.backward()
            self.assertTrue(torch.isfinite(obj))
            self.assertTrue(all(torch.isfinite(w.grad).all()for w in net.parameters()if w.grad is not None))

    def test_sources(self):
        support=outcomes(ArrayReader("Update"),self.pool)
        idx=fixed(support)
        agents={k:Switch(k)for k in DECIDE}
        orders=select(agents,public(self.pool),idx)
        for k,m in agents.items():
            x=criterion(m,support,.36)
            self.assertTrue(torch.isfinite(x))
            x.backward()
            self.assertTrue((orders[k]>=0).all() and (orders[k]<K).all())
            self.assertTrue(all(torch.isfinite(w.grad).all()for w in m.parameters()if w.grad is not None))
