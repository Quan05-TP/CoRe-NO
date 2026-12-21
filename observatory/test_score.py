"""End-to-end tests on fabricated observations. No holdout answers."""
from pathlib import Path
import tempfile
import unittest
import json
import numpy as np
from . import score,seal,inputs,calibrate


class Scoring(unittest.TestCase):
    def test_positive_negative(self):
        rng=np.random.default_rng(17)
        y=rng.normal(size=(64,2,100))
        p=np.broadcast_to(y,(8,64,2,100)).copy()
        self.assertEqual(score.energy(p,y)["skill_pct"],100.)
        self.assertEqual(score.evaluate(p,y)["field"].max(),0.)
        p[:,:,1,calibrate.CENTER]+=1.
        e=score.evaluate(p,y)
        np.testing.assert_allclose(e["change_center"],1.)
        np.testing.assert_allclose(e["change"],.4)
        w=np.full((8,64,100),.25)
        v=score.intervals(p,y,w,calibrate.CENTER)
        self.assertEqual(v["joint_pct"],0.)
        self.assertAlmostEqual(v["interval_score"],15.5)

    def test_mock_panel(self):
        rng=np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for layout in inputs.LAYOUTS:
                models,diag=seal.expected("Maze",layout)
                p=rng.normal(size=(64,2,100))
                inputs.save(root/"analytic"/f"Maze.{layout}.npz",**{k:p for k in seal.ANALYTIC})
                inputs.save(root/"trace"/f"Maze.{layout}.npz",ratios=np.ones((48,100)),scale=np.ones((64,100)))
                for slot in range(8):
                    name=f"Maze.{layout}.{slot}.npz"
                    inputs.save(root/"pred"/name,**{k:p for k in models|diag})
                    risk={k:np.ones((64,100)) for k in seal.RISK}
                    risk["used_update"]=np.array(slot%2)
                    inputs.save(root/"risk"/name,**risk)
            data,summary,cov,ind,diag=score.panel(root,"Maze",rng.normal(size=(64,2,100)))
            self.assertEqual(len(cov),36)
            self.assertEqual(len(diag),48)
            self.assertEqual(len(ind),6*64*7)
            values={t:data for t in inputs.TASKS}
            blocks={t:list(map(str,range(64))) for t in inputs.TASKS}
            a,b=score.make_contrasts(values,blocks,draws=20)
            self.assertTrue(len(a)>400 and len(b)>120)
            score.table(root/"contrasts.csv",a)
            score.table(root/"macro.csv",b)
            self.assertEqual(sum(r["stable"] for r in a if r["comparison"]=="strong"),0)

    def test_wrong_seal(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"seal.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"wrong prediction seal"):
                score.score(root,root/"report","0"*64)
            with self.assertRaisesRegex(ValueError,"inventory"):
                seal.check(root,inputs.sha(root/"seal.json"))
