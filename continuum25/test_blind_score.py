"""Fast, public checks of H25 estimands, orientations and resampling."""
import unittest
import numpy as np
from . import geometry as g,resampling as B,pathwise as P,ambiguity as A,reliability as C
R=g.R


class BlindScore(unittest.TestCase):
    def test_pairs(self):
        # The quartet average and contrasts have an exact inverse.
        rng=np.random.default_rng(98946)
        x=rng.standard_normal((600,4,16))
        m=x.mean(1)
        a,b,c=g.contrast(x).transpose(1,0,2)
        v=np.stack([m-a+b-c,m+a+b+c,m-a-b+c,m+a-b-c],axis=1)
        np.testing.assert_allclose(v,x,atol=2.e-15)
        self.assertEqual(sum(p.sum()for f,k,t,p in g.signed_bins()
                             if k!="all"and t=="all"),g.J)
        for k in (3,7):
            self.assertEqual(sum(p.sum()for f,m,t,p in g.signed_bins()
                                 if m!="all"and t==str(k)),g.M//2)
        self.assertTrue(np.array_equal(g.CONTROL[g.E.shuffled()],np.arange(g.SIM)))
        self.assertEqual(len(set(R.extras())),54)
        modes={True:137,False:94}
        for external,n in modes.items():
            names=R.prescribed(external)
            self.assertEqual(len(names),n)
            keys=B.envelope_map(names)
            self.assertEqual(len(keys["broad"]),n-2)
            self.assertEqual(len(keys["sameAll"]),86)
            self.assertEqual(len(keys["sameBudget"]),58)
            self.assertEqual(set(keys["broad"]),set(range(2,n)))

    def test_cases(self):
        rng=np.random.default_rng(751)
        groups=np.array([2,0,0,1,0,2])
        v=rng.random((8,len(groups),7))
        v[:,:,-1]=v[0,:,-1]
        d=B.distribution(v,"Inclusions",groups,270)
        np.testing.assert_allclose(d[0],v.mean((0,1)),atol=1.e-14)
        np.testing.assert_allclose(d[1:B.START],v.mean(1))
        np.testing.assert_allclose(d[1:B.START,-1],d[0,-1])
        for j,s,c in B.generator("Inclusions",groups,270):
            for w in (0,3,len(s)-1):
                idx=np.repeat(np.arange(8),s[w].astype(int))
                rows=np.repeat(np.arange(len(groups)),c[w,groups].astype(int))
                # Direct Cartesian product of the resampled factors.
                expected=v[idx][:,rows].mean((0,1))
                np.testing.assert_allclose(d[B.START+j+w],expected,atol=1.e-13)
        self.assertEqual(len(B.distribution(v,"Porous",groups,12)),B.START)
        self.assertTrue(np.isnan(g.points(0.,0.)))
        self.assertTrue(np.isnan(g.ratio(5.,0.)))
        q=np.ones(B.START+42)
        x=q.copy()
        x[2]=.7
        self.assertFalse(B.difference(.7*q,x)["stable"])
        x[2]=.71
        self.assertTrue(B.difference(.7*q,x)["stable"])
        x[9:31]=.68
        self.assertFalse(B.difference(.7*q,x)["stable"])

    def test_envelope(self):
        names=B.INTERNAL
        scores=np.ones((B.START+100,len(names)))
        scores[:,B.NOM]=.5
        scores[:,B.RAW]=.1
        scores[:,2]=.6
        scores[1:5,3]=.45
        scores[B.START+50:,3]=.45
        other=scores.copy()
        other[:,2],other[:,3]=scores[:,3],scores[:,2]
        avg=.5*(scores+other)
        c=B.Comparisons()
        c.compare(dict(task="field",panel="Macro"),avg,names,[scores,scores,other])
        z=[a for a in c.envelope if a["envelope"]=="broad"]
        self.assertGreater(z[0]["gain"],z[1]["gain"])
        self.assertTrue(z[0]["stable"])
        self.assertFalse(z[1]["stable"])
        self.assertAlmostEqual(z[1]["gain"],10.)
        self.assertAlmostEqual(z[1]["lo"],-5.)
        self.assertEqual(z[1]["wins"],4)

    def test_measurements(self):
        rng=np.random.default_rng(1451)
        for mode in R.LAYOUTS:
            d=A.differences(mode)
            sites=g.I.sites()[g.I.arrays()[mode]]
            index=rng.standard_normal((20,20))
            a=index[sites[:,0],sites[:,1]]
            np.testing.assert_allclose(A.innovation(a,d),0.,atol=0.)
            v=rng.standard_normal((160,75))
            np.testing.assert_allclose(A.innovation(v,d),v@d,atol=1.e-13)
        # Intersecting balls imply a valid worst-case lower bound for
        # a disjoint matching at the midpoint. All duplicate inputs count.
        row=A.match_edges(np.array([0,0,2]),np.array([1,2,3]),np.array([0.,.2,0.]),
                          np.array([.6,.8,.4]),4)[0]
        self.assertAlmostEqual(row["meanFloor"],.25)
        self.assertAlmostEqual(row["maxFloor"],.3)
        u=rng.standard_normal((120,3,75))
        u[:,2]=u[:,1]
        v=rng.standard_normal((120,3,16))
        s,r=A.singular(u,v)
        K=1.
        mat=rng.standard_normal((75,16))
        mat/=np.linalg.norm(mat,ord=2)
        err=g.norm2(u@mat/np.sqrt(75)-v/4.).sum(1)
        self.assertTrue((err+1.e-10>=(np.maximum(r-K*s,0.)**2).sum(1)).all())
        np.testing.assert_allclose(r[:,2]**2,g.norm2(v[:,2]-v[:,1])/32.,atol=1.e-12)


    def test_reliability(self):
        r=np.random.default_rng(233)
        for n in [1,2,69,571]:
            b=r.random(n)*.3
            v=r.random(n)*.3
            for p in (r.integers(0,6,n)/5,np.full(n,.5),r.random(n)):
                q,z,k,br=C.rankstats(p,v,b)
                self.assertEqual(z[:,0].sum(),n)
                self.assertAlmostEqual(br.mean(),np.mean((p-(v<b))**2))
                if 0<q[1]<1:
                    h=p[v<b,None]-p[None,v>=b]
                    np.testing.assert_allclose(q[5],((h==0)*.5+(h>0)).mean())
                else:
                    self.assertTrue(np.isnan(q[5]))
                for j,f in enumerate(C.CHECK):
                    d=np.sort(p)[-int(np.ceil(n*f))]
                    w=(p>d)+((p==d)*((n*f-(p>d).sum())/(p==d).sum()))
                    np.testing.assert_allclose(k[j,:3],[(w@y)/w.sum()for y in (v<b,v,b)],
                                               atol=1.e-14)
        p=np.array([0.,.5,1.])
        out=C.rankstats(p,p,p)[0]
        self.assertEqual(out[1],0.)
        self.assertEqual(out[6],1.)
        self.assertTrue(np.isnan(out[5]))

    def test_wave(self):
        x=np.arange(160,dtype=float).reshape(1,160)
        q=P.rays(x)
        np.testing.assert_array_equal(q[0,0,0,0],[0,10,20,30])
        np.testing.assert_array_equal(q[0,0,4,1],[5,15,25,35])
        np.testing.assert_array_equal(np.sort(q[:,-1,3:].ravel()),np.sort(R.core(x).ravel()))
        n=7
        v=np.random.default_rng(816).normal(size=(n,4,5,2,4))
        y=np.roll(v,1,axis=1)
        m=P.moments(v,y)
        t=P.stats(m.mean((0,1)))
        self.assertAlmostEqual(t["alignment"],0.)
        self.assertAlmostEqual(t["phase"],1.)
        self.assertAlmostEqual(t["imag"],1.)
        z=P.stats(P.moments(v,v*0.).mean((0,1)))
        self.assertTrue(np.isnan(z["phase"]))
        self.assertTrue(np.isnan(z["alignment"]))
        a,b,c=[P.moments(p,q)for p,q in zip(P.split(v),P.split(y))]
        for k in ("error","cross","pred","q_error","dc_truth","ny_truth"):
            j=P.INDEX[k]
            np.testing.assert_allclose(a[:,:,j],b[:,:,j]+c[:,:,j],atol=1.e-12)
        t=P.moments(v,2.*v)
        z=P.stats(t.mean((0,1)))
        self.assertAlmostEqual(z["alignment"],1.)
        self.assertAlmostEqual(z["gain"],2.)
        self.assertAlmostEqual(z["skill"],0.)


if __name__=="__main__":
    unittest.main()
