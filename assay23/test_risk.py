"""Numerical and alignment tests use artificial costs only."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase,main,mock
import numpy as np
from . import analysis_risk as T
from . import recipe as R
from observatory.h22.paired_risk import weights,gain


def toy(seed=7134):
    gen=np.random.default_rng(seed)
    p=T.structure()
    v=gen.gamma(5.,1.,(2,3,len(T.METHODS),8,710))
    return T.compress(v,p)


class Risk(TestCase):
    def test_permutation(self):
        ix=T.structure()
        cursor=0
        for k in T.PANEL:
            line=ix[k].ravel()
            np.testing.assert_array_equal(T.K.perm()[line],np.arange(cursor,cursor+len(line)))
            cursor+=len(line)
        self.assertEqual(cursor,710)
        with self.assertRaises(ValueError):
            T.read(Path("missing"),"invalid",Path(),Path())

    def test_resample(self):
        p=toy()
        reps=14
        ci=T.intervals(p,reps,step=6)
        q=np.random.default_rng(T.RNG)
        ws=weights(np.random.default_rng(T.RNG+37),reps,8)
        pieces=[]
        for k in T.MAIN:
            cost=p[k]
            wq=weights(q,reps,cost.shape[-1])
            out=[]
            for wt in [np.full_like(ws,1/8),ws]:
                row=[]
                for j in range(reps):
                    a=cost@wq[j]@wt[j]
                    flat=a.reshape(2,-1)
                    simple=gain(a[:,:,0],a[:,:,1:].min(-1))
                    total=gain(flat[:,0],flat[:,1:].min(1))
                    row.append(np.column_stack((simple,total)))
                out.append(row)
            pieces.append(out)
        combined=np.array(pieces)
        pieces.append(np.einsum('k,khrbc->hrbc',T.MASS,combined))
        for j in range(4):
            for i in range(2):
                np.testing.assert_allclose(ci[j,i],np.quantile(pieces[j][i],[.025,.975],axis=0
                                            ).transpose(1,2,0),atol=1.e-9,rtol=1.e-10)

    def test_rules(self):
        p=toy()
        for v in p.values():
            v[:,:,0]*=.01
            v[:,1:,0]*=2.
        result=T.inference(p,reps=11,step=4)
        self.assertTrue(all(r["passes"] for r in result.values()))
        for v in p.values():v[:,1,0]=v[:,0,0]*.25
        result=T.inference(p,reps=11)
        self.assertFalse(result["timed_expanded"]["passes"])
        self.assertTrue(result["timed_pilot"]["passes"])
        self.assertEqual(result["timed_expanded"][T.MAIN[0]]["rival"],R.MODES[0]+"::"+R.PRIMARY)
        self.assertEqual(len(list(T.summary(result))),32)
        self.assertEqual(len(list(T.data_rows(p))),1272)
        self.assertEqual(len(list(T.receipt_costs(np.ones((2,3,len(T.METHODS),8,710)),
                     T.structure(),np.zeros(710),np.zeros(710)))),424)

    def test_exact_hold(self):
        # Simulate the entire forecast file traversal without reading a record.
        rng=np.random.default_rng(781822)
        y=rng.standard_normal((710,16))
        mask=rng.integers(0,2,710)
        def load(root,name,mode,s,keys=None):
            values=np.full_like(y,R.MODES.index(mode)+1.)
            if not s:
                if name=="Hold":values=values*0.
                return dict(seconds=5.,elapsed=7.),{k:values for k in R.expected(name)}
            return {},dict(timed=values,fixed=-values)
        with mock.patch.object(T,"load",side_effect=load),mock.patch.object(T,"compare_row",return_value={}):
            err,a,b=T.gather(None,mask,y)
        self.assertEqual(len(a),640)
        self.assertEqual(len(b),22)
        np.testing.assert_allclose(err[0,0,0,0],T.rms(y-(1.+mask[:,None])))
        np.testing.assert_allclose(err[1,0,0,0],T.rms(y+(1.+mask[:,None])))
        np.testing.assert_allclose(err[0,1,0,3],T.rms(y-1.))
        np.testing.assert_allclose(err[1,2,0,7],T.rms(y+2.))

    def test_stress(self):
        p=toy()
        a=T.inference(p,11)
        p["Mixing"]*=1.e5
        b=T.inference(p,11)
        self.assertEqual(a,b)
        with TemporaryDirectory()as tmp:
            t=Path(tmp)
            R.save(t/"inventory.json",{"test":1})
            T.publish(t,t,"a"*64,p)
            R.save(t/"inference.json",a)
            T.replay(t,11)


if __name__=="__main__":main()
