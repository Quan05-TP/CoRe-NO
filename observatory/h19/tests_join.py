"""Rehearse the full anonymous join against synthetic targets only."""
from pathlib import Path
from unittest import TestCase,mock
import numpy as np
from . import cohort,outcomes as O,tournament as T,matrix as B
from ..h15 import pack


class FakePath:
    def __init__(self,p="root"):self.p=Path(p)
    def __truediv__(self,k):return FakePath(self.p/k)
    def read_bytes(self):return self.p.as_posix().encode()


class Join(TestCase):
    def test_population(self):
        expected=[]
        inputs={name:[]for name in B.PLANS}
        rows=[]
        targets={}
        docs={}
        offset=0
        for i,(group,key,n,q) in enumerate(cohort.roster()):
            record=q.copy()
            if group=="Volume":record.update(start=f"v{i}")
            elif group=="Forced":record.update(drivers=[f"f{i}b{j}"for j in range(n)])
            else:record.update(initial=f"w{i}")
            f=FakePath()/group/"reference"/(key+".npz")
            target=np.arange(offset,offset+n*600,dtype=np.float32).reshape(n,6,10,10)
            targets[f.p]=dict(delta=target)
            expected.append(target[:,-1,3:7,3:7].reshape(n,16))
            record.update(response=O.sha(f.read_bytes()))
            obs={k:target.reshape(n,600)[:,j:j+75]for j,k in enumerate(B.PLANS)}
            for k,x in obs.items():inputs[k].append(x)
            offset+=n*600
            rows.append((group,key,n,record,obs))
            docs[group+"/"+key]=dict(n=n,record=record)
        meta=dict(prior=[256,440,20,2624],units=[480,200,20,300],entries=docs,sizes=list(cohort.SIZES))
        def design(path,k):return np.vstack(inputs[k])[cohort.permutation()]
        with mock.patch.object(O.seal,"verify",return_value={}),mock.patch.object(B,"manifest",return_value=dict(identity="ok")),\
             mock.patch.object(B,"design",side_effect=design),mock.patch.object(pack,"get_digest",return_value="ok"),\
             mock.patch.object(cohort,"items",return_value=rows),mock.patch.object(O,"read",side_effect=lambda p:targets[p.p]),\
             mock.patch.object(cohort,"doc",return_value=meta):
            a=O.load(FakePath(),FakePath(),"test")
        np.testing.assert_array_equal(a["response"],np.vstack(expected))
        for k in B.PLANS:np.testing.assert_array_equal(a["inputs"][k],np.vstack(inputs[k]))
        b=T.metadata(a)
        for panel,n,k in zip(T.TRANSFER,(240,240,200,20,300),(1,1,40,20,6)):
            ix=a["subsets"][panel]
            self.assertEqual(len(set(b["unit"][ix])),n)
            self.assertEqual(len(set(b["shard"][ix])),k)
        self.assertEqual(a["hidden"].shape,(1140,5,10,10))
        self.assertEqual(a["sequence"].shape,(1140,6,10,10))
