"""H11 information audit, mathematical checks, and optional source diagnostics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import unittest
import numpy as np
from observatory import design
from . import policy as p


class Recorder:
    """Expose only explicit slices. Reject conversion of the whole buffer."""
    def __init__(self, x):
        self._x = x
        self.shape = x.shape
        self.visits = np.zeros(x.shape, dtype=np.int16)
        self.requests = []

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        result = self._x[key]
        np.add.at(self.visits, key, 1)
        self.requests.append(result.size)
        return result

    def __array__(self, *args, **kwargs):
        raise AssertionError("attempted to materialize entire archive")


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        cls.x = rng.normal(size=(33,5,20,20))
        cls.y = rng.normal(size=(33,2,100))
        cls.domains = np.arange(33)%2
        cls.policy = p.fit(cls.x, cls.y, cls.domains)
        cls.table, cls.noise = p._table()

    def test_layouts(self):
        q = self.policy
        self.assertEqual(q.layouts.shape, (6,15,2))
        self.assertEqual(q.first.shape, (10,2))
        self.assertEqual(q.extra.shape, (6,5,2))
        np.testing.assert_array_equal(q.layouts[0],design.SITES[sorted(design._farthest())])
        np.testing.assert_array_equal(q.first,design.SITES[sorted(design._farthest()[:10])])
        self.assertEqual(len(np.unique(q.layouts,axis=0)), 6)
        for i,xy in enumerate(q.layouts):
            design._check(xy)
            self.assertTrue(np.all(np.diff(xy@[20,1]) > 0))
            self.assertEqual(set(map(tuple,xy)), set(map(tuple,q.first))|set(map(tuple,q.extra[i])))

    def test_only_reads_50_then_25(self):
        for arm in p.ARMS:
            with self.subTest(arm=arm):
                archive = Recorder(self.x)
                z,ids = self.policy.acquire(archive, arm)
                n = len(self.x)
                self.assertEqual(archive.requests,[n*50,n*25])
                self.assertEqual(z.shape,(n,5,15))
                self.assertEqual(ids.shape,(n,))
                self.assertTrue(np.all((ids>=0)&(ids<6)))
                np.testing.assert_array_equal(archive.visits.sum((1,2,3)),75)
                self.assertEqual(archive.visits.max(),1)
                poisoned = np.full_like(self.x, np.nan)
                for j,k in enumerate(ids):
                    i,c = self.policy.layouts[k].T
                    np.testing.assert_array_equal(z[j],self.x[j][:,i,c])
                    poisoned[j][:,i,c] = self.x[j][:,i,c]
                self.assertFalse(archive.visits[:,:,5:15,5:15].any())
                new_z,new_ids = self.policy.acquire(poisoned,arm)
                np.testing.assert_array_equal(z,new_z)
                np.testing.assert_array_equal(ids,new_ids)

    def test_active_uses_pilot_only(self):
        first = self.policy.first
        x = self.x.copy()
        x *= 1e4
        x[:,:,first[:,0],first[:,1]] = self.x[:,:,first[:,0],first[:,1]]
        out,k = self.policy.acquire(x,"Active")
        z,ids = self.policy.acquire(self.x,"Active")
        np.testing.assert_array_equal(k,ids)
        self.assertGreater(np.linalg.norm(out-z),0.)

    def test_independent_active_decisions(self):
        q = self.policy
        v = self.x[:,:,q.first[:,0],q.first[:,1]]
        scores = q.scores(v)
        ids = q.select(v,"Active")
        np.testing.assert_array_equal(ids,scores.argmax(1))
        single = np.array([q.select(a[None],"Active")[0] for a in v])
        np.testing.assert_array_equal(single,ids)
        w = np.tile(v[::-1],(5,1,1))
        np.testing.assert_allclose(q.scores(-3*w+17),np.tile(scores[::-1],(5,1)),atol=1e-10)
        self.assertTrue(np.isfinite(scores).all() and scores.min()>=0)

    def test_flat_trace_and_controls(self):
        q = p.Policy([.34,.5,.1,.9,.8,.23])
        v = np.ones((100,5,10))
        np.testing.assert_array_equal(q.select(v,"Active"),2)
        np.testing.assert_array_equal(q.select(v,"Fixed"),2)
        np.testing.assert_array_equal(q.select(v,"Geometry"),0)
        expected = np.random.default_rng(p.SEED).integers(6,size=len(v))
        np.testing.assert_array_equal(q.select(v,"Random"),expected)
        np.testing.assert_array_equal(q.select(-7*v,"Random"),expected)
        for arm in p.ARMS:
            self.assertEqual(q.select(v[:0],arm).shape,(0,))

    def test_source_fit_uses_only_candidate_sites_and_center_labels(self):
        x,y = np.full_like(self.x,np.nan),np.full_like(self.y,np.nan)
        active = np.unique(self.policy.layouts.reshape(-1,2),axis=0)
        i,j = active.T
        x[:,:,i,j] = self.x[:,:,i,j]
        y.reshape(-1,2,10,10)[:,:,3:7,3:7] = self.y.reshape(-1,2,10,10)[:,:,3:7,3:7]
        q = p.fit(x,y,self.domains)
        np.testing.assert_allclose(q.risks,self.policy.risks)
        # A known optimum for the fixed design.
        y = np.zeros_like(self.y)
        readings = design.read(self.x,q.layouts[4])
        y[:,1].reshape(-1,10,10)[:,3:7,3:7] = p._prediction(
            readings,p._bank()[-1][4]).reshape(-1,4,4)
        optimum = p.fit(self.x,y,self.domains)
        self.assertEqual(optimum.fixed,4)
        self.assertLess(optimum.risks[4],1.e-25)
        np.testing.assert_array_equal(optimum.layouts,self.policy.layouts)

    def test_information_shapes_rejected(self):
        q = self.policy
        for x in [self.x, np.ones((5,5,15)),np.full((2,5,10),np.nan)]:
            with self.assertRaises(ValueError):
                q.select(x,"Active")
        with self.assertRaises(ValueError):
            q.select(np.ones((1,5,10)),"bad")
        with self.assertRaises(ValueError):
            q.acquire(np.ones((2,5,10)),"Fixed")
        with self.assertRaises(ValueError):
            p.fit(self.x,self.y[:,:1],self.domains)

    def test_conditional_covariance_by_augmented_kriging(self):
        q = self.policy
        a = p._history(q.first)
        # Compare to a full KKT solve with a free common mean. A difference
        # target has zero intercept and a block observation has unit intercept.
        for lay,basis in enumerate(q.extra):
            b = p._history(basis)
            coef,bb,bd = q._extensions[lay]
            for law in (3,35,52,70):
                k = self.table[law]
                aa = p._cov(k,a,a)+self.noise[law]*np.eye(50)
                ja = np.block([[aa,np.ones((50,1))],[np.ones((1,50)),np.zeros((1,1))]])
                ab = np.vstack((p._cov(k,a,b),np.ones(25)))
                ad = np.vstack((p._response(k,a),np.zeros(16)))
                w = np.linalg.solve(ja,ab)
                np.testing.assert_allclose(coef[law],w[:-1],atol=2.e-8)
                np.testing.assert_allclose(bb[law],p._cov(k,b,b)
                    +self.noise[law]*np.eye(25)-ab.T@w,atol=2.e-8)
                np.testing.assert_allclose(bd[law],p._response(k,b)-w.T@ad,atol=2.e-8)
                self.assertGreater(np.linalg.eigvalsh(bb[law]).min(),0.)

    def test_mixture_matches_explicit_total_covariance(self):
        q = self.policy
        first = self.x[:2,:,q.first[:,0],q.first[:,1]]
        scores = q.scores(first)
        a = first[0].reshape(-1)
        z,w,scale,d = p._evidence(((a-a.mean())/a.std())[None],q._pilot)
        for j,(coef,bb,bd) in enumerate(q._extensions):
            b = z[0]@coef
            vb,cb = np.zeros((25,25)),np.zeros((25,16))
            for law,prob in enumerate(w[0]):
                vb += prob*(bb[law]*scale[0,law]+np.outer(b[law],b[law]))
                cb += prob*(bd[law]*scale[0,law]+np.outer(b[law],d[0,law]))
            vb -= np.outer(w[0]@b,w[0]@b)
            cb -= np.outer(w[0]@b,w[0]@d[0])
            expected = np.trace(cb.T@np.linalg.solve(vb,cb))/16.
            self.assertAlmostEqual(expected,float(scores[0,j]),places=10)


def _val_predictions(x,q):
    # Source validation only, with all six counterfactual layouts for analysis.
    from observatory import inputs
    from subspace import physical
    from latent import bank
    predictions = {"Proxy":[],"SpectralProbe":[],"Trace":[]}
    for xy,parameters in zip(q.layouts,p._bank()[-1]):
        readings = design.read(x,xy)
        predictions["Proxy"].append(p._prediction(readings,parameters))
        grid,_,scale = inputs.normalize(x,xy)
        with inputs.layout(xy):
            spectral = physical.predict(grid)["SpectralProbe"]
            trace = bank.predict(grid)[0]
        for name,pred in (("SpectralProbe",spectral),("Trace",trace)):
            inc = design._center(pred,len(pred))
            predictions[name].append(inc*scale[:,0])
    return {key:np.stack(parts,axis=1) for key,parts in predictions.items()}


def diagnostic(src):
    """Print source-validation summaries. No outputs or fitted changes."""
    manifest = json.loads((src/"manifest.json").read_bytes())
    for fold in design.DOMAINS:
        train = [key for key in design.DOMAINS if key!=fold]
        x,y,domain,groups = design._load(src,manifest,train,"train")
        t = time.perf_counter()
        q = p.fit(x,y,np.unique(domain,return_inverse=True)[1])
        dt = time.perf_counter()-t
        v,w,val_id,vg = design._load(src,manifest,train,"val")
        if groups.intersection(vg):
            raise ValueError("duplicate trajectory")
        # Match inputs.source's validation order within the source cache.
        by_domain = []
        for task in train:
            groups = manifest[task+".val.npz"]["group"]
            order = sorted(range(len(groups)),key=lambda j:sha256(groups[j].encode()).digest())
            by_domain.append(np.flatnonzero(val_id==task)[order])
        rows = np.concatenate([a[k:k+24] for k in (0,24) for a in by_domain])
        v,w,val_id = v[rows],w[rows],val_id[rows]
        target = design._center(w,len(w))
        # The simulator prepends train to validation in the source-cache calls.
        first = np.concatenate([x,v])[:,:,q.first[:,0],q.first[:,1]]
        chosen = {arm:q.select(first,arm)[len(x):] for arm in p.ARMS}
        forecasts = _val_predictions(v,q)
        print(fold,"fit seconds",round(dt,4),"fixed",q.fixed,"risks",q.risks.round(6))
        for task in train:
            rows = np.flatnonzero(val_id==task)
            count = np.bincount(chosen["Active"][rows],minlength=6)
            print("source",task,"Active counts",count)
            energy = np.mean(target[rows]**2,axis=1)
            denom = energy.mean()
            draws = np.random.default_rng(39027).integers(len(rows),size=(5000,len(rows)))
            for name,pred in forecasts.items():
                err = np.mean((pred-target[:,None])**2,axis=-1)
                skills = [100*(1.-err[rows,idx[rows]].mean()/denom) for idx in chosen.values()]
                best = 100*(1.-err[rows].mean(0).min()/denom)
                oracle = 100*(1.-err[rows].min(1).mean()/denom)
                delta = err[rows,0]-err[rows,chosen["Active"][rows]]
                diff = 100*delta[draws].mean(1)/energy[draws].mean(1)
                lo,hi = np.quantile(diff,[.025,.975])
                print(name,dict(zip((*p.ARMS,"BestLayout","Oracle"),
                                    np.round([*skills,best,oracle],4).tolist())),
                      "vs Geometry 95% interval",np.round([lo,hi],4),flush=True)


if __name__ == "__main__":
    if "--source" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--source",type=Path,required=True)
        diagnostic(parser.parse_args().source)
    else:
        unittest.main()
