"""Canonical clusters and descriptive strata. No target values are used."""
from collections import OrderedDict
import numpy as np
from . import protocol as A,receipt as R


ORDER="2bb13ec63760bd1944b768c9e26a0f329645c386edca2e9673dde18b2765860a"
ROWS="04d5c9360c3a4693035888804921fda249055e0602e93c269d0dc55057a8732a"
SHARED=tuple(map(str,range(67,79)))


def columns(panel,identifier):
    parts=identifier.split('_')
    if panel in ("Room","Air"):
        stride="stride"+parts[-2]
        early=int(parts[-1]) < (8 if panel=="Room"else 16)
        age="early"if early else "late"
        return (stride,age,stride+"_"+age)
    if panel=="Piv":
        level="Ra"+parts[0][3:].split("t")[0]
        width="width"+parts[1]
        stride="stride"+parts[2]
        return (level,width,stride,width+"_"+stride,level+"_"+width+"_"+stride)
    if panel in A.HEAT:
        width="width"+parts[2]
        clock={"12":"dt030","30":"dt075","60":"dt150"}[parts[-2]]
        return (width,clock,width+"_"+clock)
    if panel=="Mantle":
        width="width"+parts[1]
        clock="start"+parts[-2]+"_step"+parts[-1]
        return (width,clock,width+"_"+clock)
    raise ValueError(panel)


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
            if k in A.HEAT:
                assert set(original)==set(SHARED)
                seq=SHARED
            self.names[k]=seq
            self.segments[k]=slice(j,j+g)
            j+=g
            for i,(panel,identifier,tag)in enumerate(labels[sl]):
                assert panel==k
                for name in columns(k,identifier):
                    extra.setdefault(k+"/"+name,[]).append(lo+i)
            lo+=n
        assert lo==A.RECORDS and j==sum(A.GROUPS)==73
        assert len(extra)==8+11+45+45+15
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
