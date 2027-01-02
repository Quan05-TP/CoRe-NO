"""Exercise all observation bindings including alternate response banks."""
import tempfile,torch
from pathlib import Path
from verify544 import check
from use552 import replace,sources,stamps,COMMON,VIEWS,BANK,HELD,TEST,UVIEW
from evidence551 import UNION,UHELD
from stage import put,sha
from ledger529 import pieces
from blind529 import process_raw
from batched540 import bind,run_pressure

def verify():
    torch.set_num_threads(1)
    check()
    assert sources(COMMON,'val')==[COMMON] and sources(COMMON,'test')==[TEST]
    for key in VIEWS:
        if key==UVIEW:
            assert sources(key,'train')==[COMMON,UNION] and sources(key,'test')==[TEST,UHELD]
            continue
        assert sources(key,'val')==[COMMON,BANK] and sources(key,'test')==[TEST,HELD]
    with tempfile.TemporaryDirectory()as folder:
        home=Path(folder)
        hashes=[]
        for bank in (TEST,HELD,UHELD):
            for i in range(4):
                p=home/bank/'sv'/'clean'/str(i)/'done.json'
                p.parent.mkdir(parents=True)
                put(p,dict(number=i,method=bank))
                hashes.append(sha(p))
        assert stamps(home,'sv',COMMON,'clean','test')==hashes[:4]
        assert all(stamps(home,'sv',k,'clean','test')==hashes[:8] for k in VIEWS if k!=UVIEW)
        assert stamps(home,'sv',UVIEW,'clean','test')==hashes[:4]+hashes[8:]
    h=torch.randn(5,20,10,10)
    z=torch.randn(5,4,10,10)
    m=torch.randn(5,320*64)
    v=torch.randn(5,13)
    y=replace(h.clone(),torch.cat([v,m],1),z)
    x=bind(y.x,v,m,'full-lpd')
    assert torch.equal(x.x[:,:12],h[:,:12]) and torch.equal(x.x[:,16:],h[:,16:])
    assert torch.equal(x.x[:,12:16],z) and torch.equal(x.v,y.v)
    print('four pressure profile bindings passed',flush=True)
if __name__=='__main__':verify()
