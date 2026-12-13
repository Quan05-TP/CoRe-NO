"""Create explicitly marked tiny fixtures, never admissible for a real experiment."""
from pathlib import Path
import argparse,sys,json
import numpy as np
from other_data import publish,save_split
from schedule import CASES
from run import BUDGET


def populate(root):
    def fixture(t,folder):
        rng=np.random.default_rng(sum(map(ord,t)))
        splits={}
        for part,n in [('train',18),('val',3),('test',3)]:
            k=BUDGET.get(t,16) if part!='test' else 20
            air=t in ('AR','AA','AF','AG','AR0')
            m=24 if air else 16
            d=9 if air else 11 if t=='LK' else 3
            c=4 if air or t in ('HX','HXN') else 3 if t in ('LDC','LDN','LC','LR','ON') else 1
            x=rng.uniform(size=(n,m,d)).astype('f')
            if air:
                x[...,2]=1
                x[...,7:]=0
                if t in ('AR','AG','AA'):
                    x[:,:16,7]=1
                    x[:,:16,8]=rng.normal(size=(n,16))
            q=rng.uniform(size=(n,k,2))
            y=(q[...,:1]+x[:,0:1,-1:])*np.arange(1,c+1)
            extra={}
            if t=='LK':
                extra.update(station_group=np.arange(n),weather_cell=np.arange(n)//3)
            if t=='AF':
                mask=np.ones((n,k),bool)
                mask[::2,-2:]=False
                extra['mask']=mask
            splits[part]=save_split(folder,part,x,q,y,[f'{part}_{i}' for i in range(n)],**extra)
        return dict(splits=splits,diagnostic=True,scope='UNIT TEST ONLY, SYNTHETIC')
    for t in ['RD']+[r[0] for r in CASES if r[0] not in ('CH','XC')]:
        publish(root,t,lambda out:fixture(t,out))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from zero423.cht.generate import run
    run(root,'cpu',smoke=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    dest=p.parse_args().root
    dest.mkdir(parents=True,exist_ok=False)
    populate(dest)
