"""Check chronology and site routing of a synthetic instrument."""
from scipy.signal import lfilter,firwin
import numpy as np
from reach33.rooms import readout,table,MESH,I,J
from inverse29 import sampling as S


def check():
    rng=np.random.default_rng(341302)
    for label,cut,fs,nt,n in (("Room",np.arange(12,193,12)[None],5500,25,300),
                            ("Mesh",MESH[None],2400,41,9000)):
        q=rng.normal(size=(len(I),1,n))
        b=firwin(nt,fs,fs=48000,window="hann")
        a=lfilter(b,1.,q,axis=-1)
        times,ids=table(label,label,cut)
        h=readout(q,label,times)
        i,j,t=S.SITES.T
        for k,u in enumerate(times.reshape(-1,7)):
            p=np.where(u[None,:]<0,0.,a[:,0,u])
            np.testing.assert_allclose(p,h[k][:,I,J].T,rtol=2.e-6,atol=1.e-7)
        # Future values cannot change any transmitted scalar.
        first=times.flatten()[4]
        z=q.copy()
        z[:,:,first+1:]*=-2.
        v=readout(z,label,times)
        np.testing.assert_array_equal(S.history(h)[:1],S.history(v)[:1])
        assert not np.array_equal(h[0,-1,8:12,8:12],v[0,-1,8:12,8:12])
        print(label,len(ids),"passed",flush=True)


if __name__=="__main__":check()
