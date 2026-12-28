import unittest
from . import costs as c


class CostTest(unittest.TestCase):
    def test_clock(self):
        row = dict(stats=dict(model="A",seed=1,lr=0.,batch=128,parameters=4,peak_bytes=7,
                              setup=.2,limit=4.,used=dict(time=(12,3.),fixed=(16,5.)),
                              steps=16,seconds=6.,draw="abcdef"))
        a = c.detail("reader","",0,row,"123")
        row["stats"]["seconds"]=10.
        b = c.detail("reader","",1,row,"123")
        self.assertEqual(list(c.summary([a,b]))[0][-2:],(8.,16.))
        row["stats"]["limit"]=2.
        with self.assertRaises(ValueError): c.detail("reader","",1,row,"123")

    def test_forward(self):
        n = c.expected(c.p.NAMES[0])
        x = dict(batch=128,rows=99*n,seconds=99*n/1e6)
        r = c.timing(c.p.NAMES[0],"A_5_time",x)
        self.assertEqual(r[:5],("gpu_reader","A","5","time",99*n))
        q=[(*r[:4],"a",*r[4:],1.),(*r[:4],"b",n,n*3e-6,3.)]
        self.assertAlmostEqual(list(c.speeds(q))[0][-1],1.02)
        for key,cost,rows in [("order_A",36.,6*n),("pay_A",12.,270*n)]:
            op=c.timing(c.p.NAMES[0],key+"_4_fixed",dict(seconds=[[2.,4.]]*6))
            self.assertEqual(op[1:],("A","4","fixed",rows,cost))
        op=c.timing(c.p.NAMES[0],"order_4_fixed",dict(seconds=1.))
        self.assertEqual(op[1:],(c.p.NOMINEE,"4","fixed",6*n,1.))
