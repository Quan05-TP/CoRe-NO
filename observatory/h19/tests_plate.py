import unittest
import numpy as np
from . import stock,plates,pulse,matrix


class ThermalMixture(unittest.TestCase):
    def test_schedule(self):
        # Check balance in each of the four partitions and disjoint seeds.
        assigned=[]
        grids=[]
        seen=set()
        for i in range(plates.NSTEPS):
            for slot in range(8):
                s=plates.stationary(slot,i)
                family="stationary"if s else plates.schema(slot,i)
                assigned.append((min(3,i%16),family))
                base=pulse.BASE if s else plates.BASE
                self.assertNotIn(base+i*8+slot,seen)
                seen.add(base+i*8+slot)
                if s:
                    x,z,stride,f,grid=pulse.cadence(slot,i,False,True)
                    grids.append((min(3,i%16),x))
                    self.assertEqual(len(set(grid)),1)
                    d=dict(schema="pulse",cadence=1./stride,seed=base+i*8+slot,n=z,nx=x,
                        schedule=np.array(grid),wall=.000001)
                    self.assertEqual(stock.check(d,"rolls",slot,i),z)
                    d["schedule"][-2]+=1
                    with self.assertRaises(ValueError):stock.check(d,"rolls",slot,i)
                else:
                    z,k,_,h,_,gap=plates.settings(slot,i)
                    d=dict(schema=family,cadence=gap/k,seed=base+i*8+slot,n=z,half=h,wall=0.)
                    self.assertEqual(stock.check(d,"rolls",slot,i),z)
        for name in ("stationary","forced","broad","slow"):
            self.assertEqual([assigned.count((i,name))for i in range(4)],[6,6,6,78])

        for n in (96,120,144,160):
            self.assertEqual(sum(nx==n for fold,nx in grids),24)
            for fold in range(4):self.assertIn((fold,n),grids)

    def test_batch(self):
        for k in matrix.REGIMES:
            self.assertEqual(matrix.BATCH%(2*len(stock.sources(k))),0)
