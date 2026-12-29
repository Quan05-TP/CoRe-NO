import unittest
import numpy as np
from . import repeat as r


class TestRepeat(unittest.TestCase):
    def test_coupling(self):
        self.assertEqual(r.cluster("55a","Plume"),r.cluster("57a","Plume"))
        self.assertNotEqual(r.cluster("55a","Plume"),r.cluster("56a","Plume"))
        self.assertNotEqual(r.cluster("55a","Rolls"),r.cluster("57a","Rolls"))

    def test_contrasts(self):
        # The best shared competitor is worse than Census. Different specialists
        # can win on either cohort. No numerical tolerance for a false victory.
        a=np.full((3,1,27,len(r.READERS),2),1.5)
        a[:,:,:,0]=1.
        a[0,:,:,1]=.8
        a[1,:,:,2]=.8
        a[2,:,:,3]=.8
        rows={z["reference"]:z for z in r.contrasts(a,"Macro","time",14)}
        self.assertAlmostEqual(rows["Envelope"]["gain_pc"],-25.)
        self.assertGreater(rows["BestShared"]["gain_pc"],0.)
        self.assertEqual(rows["BestShared"]["wins"],8)
        self.assertEqual(rows["Envelope"]["wins"],0)
        self.assertEqual(rows["Envelope"]["rank"],1)
