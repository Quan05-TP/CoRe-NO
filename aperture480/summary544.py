"""Verify validation-only invariants and merge the geometry diagnostics."""
from pathlib import Path
from collections import defaultdict
import csv,sys,json
import numpy as np
from effects import publish
from diagnostic540 import TESTS
from stage import sha
from profiles512 import REGIMES
from extended538 import main

def read(p):
    with p.open(newline='')as f:return list(csv.DictReader(f))

def reports(home):
    d=home/'diagnostic540'
    rows=[]
    for slot in range(8):
        p=d/f'slot{slot}.csv'
        rec=json.loads(p.with_suffix('.json').read_bytes())
        assert rec['digest']==sha(p)
        task='sv' if slot<4 else 'sm'
        _,arm,_=TESTS[slot%4]
        lines=read(p)
        assert rec['task']==task and [r['kind']for r in lines]==list(REGIMES)
        for r in lines:
            assert (r['task'],r['arm'],int(r['n']))==(task,arm,1000)
            assert float(r['max_check'])<.0002
            assert 0<=float(r['with_location'])<=float(r['gain_only'])+1.e-8<=float(r['relative'])+2.e-8
        rows.extend(lines)
        avg=lambda k:round(float(np.mean([float(r[k])for r in lines])),7)
        print('replayed',task,arm,*[avg(k)for k in ('relative','gain_drop','translation_drop','distance')],flush=True)
    assert len(rows)==56
    publish(d/'registration.csv',rows)
    pairs=[]
    for task in ('sv','sm'):
        r=read(d/(task+'_transfer.csv'))
        fields={(i,m,c)for i in (1,2)for m in ('geometric','field','dipole')for c in (48,128,320)}
        assert len(r)==18 and {(int(q['axis']),q['model'],int(q['frequencies']))for q in r}==fields
        cells=defaultdict(dict)
        for row in r:
            assert row['task']==task and int(row['n'])==256
            assert 0<=float(row['min'])<=float(row['remaining'])<=float(row['max'])
            cells[row['axis'],row['frequencies']][row['model']]=float(row['remaining'])
        for pos,a in cells.items():
            assert a['field']<=a['dipole']+1.e-7<=a['geometric']+2.e-7
            print('linearization',task,*pos,*[round(a[k],5)for k in ('field','dipole','geometric')])
        pairs.extend(r)
    publish(d/'propagation.csv',pairs)

if __name__=='__main__':
    home=Path(sys.argv[1])
    for arg in sys.argv[2:]:
        if arg=='reports':reports(home)
        else:main(home,arg)
