"""Run training-only delay calibration on the cluster before the main experiments."""
from pathlib import Path
import numpy as np,sys,time
from rangefit import run

def main(root,slot):
    # For early throughput checks use the available SCD training prefix only.
    task='sv' if slot<4 else 'sm'
    src=root.parent/'preview'/task
    for _ in range(450):
        if all((src/(k+'.npy')).exists() and (src/(k+'.npy')).stat().st_size>=2304*s*4
               for k,s in [('pressure',65536),('signal',32*2030)]):break
        time.sleep(2)
    for m in (64,128):
        run(src,root/f'fit{slot}_{m}.npz',list(range((slot%4)*8,(slot%4+1)*8)),2304,m)

if __name__=='__main__':main(Path(sys.argv[1]),int(sys.argv[2]))
