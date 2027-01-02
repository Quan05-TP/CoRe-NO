"""CPU integrity tests for staged inference. No held-out targets are loaded."""
import sys,tempfile,json
from pathlib import Path
from collections import Counter
from stage import sha,put
import verify533
from inference564 import expected,SEALED,profile,HELD,UHELD
from manifest559 import locked,key,plan,extras,check_older,new_specs
from schedule554 import read,assign,build,order,SEEDS,TASKS
from score533 import groups
from ledger529 import pieces,native
from challenge527 import CONDITIONS
from sources import check
from use552 import COMMON,VIEWS
from local517 import location
from space558 import required
from evidence551 import source_for,BANK,UNION
from verify544 import check as bindings
import torch

def all_checks(home):
    torch.set_num_threads(1)
    bindings()
    with tempfile.TemporaryDirectory()as t:verify533.unit(Path(t))
    data=locked(home)
    assert len(locked(home)['pressure'])==96
    assert len(CONDITIONS)==9
    coll=[]
    rows=[]
    for i in range(8):
        own=expected(home,i)
        for r in own:
            assert r['task']in TASKS
            files=18 if r['track']=='pressure'else 2 if r['method']in ('global','stack')else 1
            rows.append(dict(task=r['task'],folder=r['folder'],token=r['token'],track=r['track'],files=files))
            if r['clock']!='legacy':
                q=assign(home,r)
                if q['cap']:assert q['allocated']>1100
                assert q['seed']in SEEDS
                if q['track']=='pressure'and r['view']!=COMMON:
                    assert source_for(r['view'],True)in (HELD,UHELD)
            coll.append((r,dict(weights='a'*64)))
    p=plan(coll)
    for i in range(8):
        assert [key(q)for q in expected(home,i)]==[key(q)for q in p['jobs'][str(i)]]
    assert len(list(pieces(p)))==216
    for task in TASKS:
        root=home/'linear524'/task
        entry=read(root/'test.json')
        assert entry['coefficients']==sha(root/'estimators.pt')
        assert entry['sha256']==sha(root/'test.npy')
        rows.append(native(home,task))
        print('source verified',task,flush=True)
    assert sum(r['files']for r in rows)==1900
    jobs=Counter((key(r),k)for i in range(8)for t,k,items in groups(rows,i)for r in items)
    assert len(jobs)==988 and max(jobs.values())==1
    assert jobs==Counter((key(r),k)for r in rows for k in (CONDITIONS if r['track']=='pressure'else ('bp',)))
    check(home/'upstream','omni')
    for r in extras():check_older(home,r)
    fits=new_specs(home,'bp',data,complete=False)
    print('confirmed fits',len(fits),flush=True)
    for name in ('sv','sm'):
        v=[read(home/q/name/'clean'/'0'/'done.json')for q in (BANK,UNION)]
        print('validation branch sizes',name,[a['context']['df']for a in v],flush=True)
        for q in (BANK,UNION,COMMON):
            p=home/q/name
            rows=[p/s/str(j)/'done.json'for s in required(q)for j in range(4)]
            assert all(a.read_bytes()==(location(home)/a.relative_to(home)).read_bytes()for a in rows)
    print('checked 216 planned plus 4 native, 1900 files and 988 scores, both training arrays',flush=True)

if __name__=='__main__':
    assert __debug__
    all_checks(Path(sys.argv[1]))
