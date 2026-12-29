import unittest
from . import horizon_report as report


class Report(unittest.TestCase):
    def test_gate(self):
        x=[]
        for t in report.CLOCKS:
            for v in report.VIEWS:
                for p in tuple(report.FAMILIES)+("Macro",):
                    for k in ("Envelope","Matched"):
                        x.append(dict(tick=t,view=v,panel=p,cluster="file",subset="gap14",
                                      reference=k,wins="6",gain_pc=".9",lo_pc=".05",hi_full="1.01"))
        self.assertTrue(report.combine(x,True)["success"])
        self.assertFalse(report.combine(x,False)["success"])
        a=next(z for z in x if z["panel"]=="Macro" and z["reference"]=="Matched" and z["view"]=="decision")
        a["lo_pc"]="0"
        self.assertFalse(report.combine(x,True)["success"])
        a["lo_pc"]="0.1"
        for i,p in enumerate(report.FAMILIES):
            if i==2:break
            next(z for z in x if z["panel"]==p and z["tick"]==report.CLOCKS[i]
                 and z["reference"]=="Envelope" and z["view"]=="adaptive")["wins"]="3"
        self.assertFalse(report.combine(x,True)["success"])

    def test_degenerate(self):
        for p,s,c in ((0,0,0),(4,-2,-1),(9,3,1)):
            m=report.ratios(1,p,s,1,1)
            self.assertEqual(m["cosine"],c)
            self.assertGreaterEqual(m["sse"],m["best_sse"])
