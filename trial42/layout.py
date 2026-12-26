"""Canonical clusters and descriptive strata. No target values are used."""
from collections import OrderedDict
import numpy as np
from . import experiment as A,receipt as R


ORDER="da3821e6b9e2e197d8021843a68f9cffbad8212637edba302934297231af220e"
ROWS="d01c07a69c3b993ceae047bfcebb167aad7a5b793c8c2d5a7164ece034a92b04"
OUT={"cylinder":tuple(range(10)),
     "controlled_cylinder":(0,1,2,3,4,6,16,17,18,19),
     "foil":(2,4,6,7,10,11,13,15,18,19)}


def columns(panel,identifier):
    task,j,first,d,w,i,k=identifier.split("_")
    assert task=="Real"+str(A.PANELS.index(panel))
    width="width"+w
    clock="gap"+d
    yield width
    yield clock
    yield width+"_"+clock
    if panel in OUT:
        yield "out" if int(j)in OUT[panel]else "in"


class Layout:
    def __init__(self,labels,order):
        assert R.pin(labels.tolist())==ROWS and R.pin(order.tolist())==ORDER
        self.order=np.argsort(order)
        assert np.array_equal(order[self.order],np.arange(A.RECORDS))
        self.slices=OrderedDict()
        self.names={}
        self.segments={}
        extra=OrderedDict()
        j=lo=0
        for k,n,g in zip(A.PANELS,A.COUNTS,A.GROUPS):
            assert n%g==0
            sl=slice(lo,lo+n)
            self.slices[k]=sl
            group=labels[sl,2].reshape(g,-1)
            assert (group==group[:,:1]).all()and len(set(group[:,0]))==g
            original=tuple(group[:,0].tolist())
            seq=original
            self.names[k]=seq
            self.segments[k]=slice(j,j+g)
            j+=g
            for i,(panel,identifier,tag)in enumerate(labels[sl]):
                assert panel==k
                for name in columns(k,identifier):
                    extra.setdefault(k+"/"+name,[]).append(lo+i)
            lo+=n
        assert lo==A.RECORDS and j==sum(A.GROUPS)==94
        assert len(extra)==5*15+6
        self.extra={k:np.array(v,dtype=int)for k,v in extra.items()}
        self.indices={k:np.array([list(labels[self.slices[k],2][::n//g]).index(x)
                          for x in self.names[k]],dtype=int)
                      for k,n,g in zip(A.PANELS,A.COUNTS,A.GROUPS)}
        self.block=j
        self.width=j+len(extra)

    def group(self,x):
        assert x.shape[0]==A.RECORDS
        chunks=[]
        for k,sl in self.slices.items():
            q=len(self.names[k])
            a=x[sl].reshape(q,-1,*x.shape[1:]).mean(axis=1)
            chunks.append(a[self.indices[k]])
        chunks.append(np.stack([x[ix].mean(axis=0)for ix in self.extra.values()]))
        v=np.concatenate(chunks)
        assert v.shape[0]==self.width
        return v

    def meta(self):
        return dict(physical={k:list(v)for k,v in self.names.items()},
                    strata=[[k,len(v)]for k,v in self.extra.items()])

    def test(self,labels):
        x=np.arange(A.RECORDS*2).reshape(-1,2)
        grouped=self.group(x)
        for k,s in self.segments.items():
            np.testing.assert_allclose(grouped[s].mean(0),x[self.slices[k]].mean(0))
            for i,name in enumerate(self.names[k]):
                m=(labels[:,0]==k)&(labels[:,2]==name)
                np.testing.assert_allclose(grouped[s][i],x[m].mean(0))
        return self.width
