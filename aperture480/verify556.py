"""Verify repeated schedules, transfer equivalence and training caps without test labels."""
from pathlib import Path
import sys,time,json
import torch
import numpy as np
from confirm555 import preflight,study
from schedule554 import build,assign,check_record,BP,PRESSURE,CLOCKS,SEEDS,read
from profiles512 import REGIMES
from challenge527 import CONDITIONS,perturb
from project521 import expand
from stage import sha,put
from effects import publish
from contexts524 import TASKS
from use552 import COMMON,VIEWS
from batched540 import bind
from lag545 import LAGS
from fit522 import KINDS
from verify553 import check

def main(home):
    torch.set_num_threads(3)
    preflight(home)
    assert len(PRESSURE)==8 and len(BP)==4
    check()
    z=torch.randn(128,32,320,dtype=torch.complex64)
    for kind in REGIMES:
        ids=torch.arange(len(z))
        y=perturb(z,ids,kind,106581)
        for j in range(4):
            assert torch.allclose(perturb(z[j::4],ids[j::4],kind,106581),y[j::4],atol=1.e-6,rtol=1.e-5)
    bp=build('bp')
    pres=build('pressure')
    for block in (bp,pres):
        assert len(block)==96
        assert len(set((r['method'],r['seed'],r['task'],r['clock'])for r in block))==96
        assert all(r['clock']in CLOCKS and r['seed']in SEEDS for r in block)
        assert all(r['folder'].isidentifier()for r in block)
        assert all(r['view']in (COMMON,*VIEWS,'linear524','raw') for r in block)
    assert not set(r['folder']for r in bp)&set(r['folder']for r in pres)
    assert all(r['arm']in KINDS+LAGS+('modl','rawnet') for r in pres)
    for r in bp:
        a=assign(home,r)
        if r['cap']:assert 1200<a['allocated']<=1590
    schedule=home/'paired554_design.json'
    put(schedule,dict(bp=bp,pressure=pres,seeds=list(SEEDS),clocks=list(CLOCKS)))
    print('paired specification',sha(schedule),len(pres),len(bp),flush=True)

if __name__=='__main__':main(Path(sys.argv[1])if len(sys.argv)>1 else Path('aperture480'))
