"""Small CPU tests for model bindings and the distributed ledger."""
import json,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from batched540 import bind,STEER,MODES,POLICIES,KINDS,LAGS
from ledger529 import pieces
from stage import put,sha
from shard544 import collect
from summary544 import reports

def check():
    h=torch.randn(5,20,8,8)
    v=torch.randn(5,13)
    m=torch.randn(5,64*320)
    modes=STEER+KINDS+MODES+POLICIES+LAGS
    assert len(set(modes))==len(modes)
    for mode in MODES+POLICIES:
        x=bind(h,v,m,mode)
        assert x.x is h and x.v is v
    for mode in STEER+KINDS+LAGS:
        x=bind(h,v,m,mode)
        assert x.x is h and torch.equal(x.v[:,13:],m) and torch.equal(x.v[:,:13],v)
    for mode in ('lpd','modl','corrected','plpd','primal'):
        x=bind(h,v,m,mode)
        assert torch.equal(x.x,h[:,12:16]) and x.v is m
    norm=SimpleNamespace(normfactor=torch.rand(1,m.size(1))+.002)
    x=bind(h,v,m,'learned',norm)
    assert torch.equal(x,(m/norm.normfactor).clamp(-15.,15.))
    with tempfile.TemporaryDirectory()as t:
        p=Path(t)
        jobs={str(i):[dict(track='bp',folder='fit',token='sv_run_'+str(i),weights='1'*64)]for i in range(8)}
        plan=p/'jobs.json'
        put(plan,dict(jobs=jobs,split='test',release='OADAT'))
        for i in range(8):
            put(p/f'part{i}.json',dict(slot=i,plan=sha(plan),items=jobs[str(i)]))
        assert len(collect(p,plan))==8
        bad=p/'part1.json'
        r=json.loads(bad.read_bytes())
        r['items'][0]['weights']='2'*64
        bad.write_text(json.dumps(r))
        try:collect(p,plan)
        except AssertionError:pass
        else:raise AssertionError('changed record accepted')
        jobs['1']=jobs['0']
        try:list(pieces(dict(jobs=jobs)))
        except AssertionError:pass
        else:raise AssertionError('duplicate accepted')
    print('all history bindings and distributed bookkeeping verified',flush=True)
if __name__=='__main__':check()
