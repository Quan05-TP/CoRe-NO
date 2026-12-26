"""End-to-end synthetic inventory, group, and report check. No target files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from . import statistics as Z,forward as F,analysis as A
from interior50 import extra as E


class TestReport(unittest.TestCase):
    def test_field_report(self):
        rng=np.random.default_rng(3829)
        key="Porous"
        m=np.array([[j,a,s,t] for j in range(2)for a in E.LARGE for t in range(6)
                    for s in E.WIDTHS for _ in range(16)],dtype="i")
        y=rng.normal(size=(len(m),16))
        tab=Z.Tabulate(key,m,y)
        a=rng.normal(size=(len(y),3,16)).astype("f")
        b=np.zeros_like(a)
        for k in F.ALL:
            if k==F.PROPOSAL:continue
            tab.add("Cross",None,(k,),dict(pred=(b if k=="Hold"else a)[None]))
        conf=rng.normal(size=(len(y),3,7))
        conf[:,:,4:]=rng.random((len(y),3,3))
        for clock in A.G.CLOCKS:
            for slot in range(8):
                tab.add("Cross",(clock,slot),(F.PROPOSAL,),dict(pred=a[None],confidence=conf))
        scores=tab.finish()
        study=A.Study(key,tab.index,scores)
        with TemporaryDirectory()as d:
            folders=Path(d)
            rows=study.report(folders)
            for k in ("decision","strata","ordering","selective"):
                self.assertTrue(rows[k])
                self.assertTrue((folders/(k+".csv")).is_file())
            self.assertTrue(all("noPotential"in r for r in rows["strata"]))


if __name__=="__main__":unittest.main()
