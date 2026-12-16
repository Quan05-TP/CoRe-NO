"""Read the fixed DeepMind cylinder_flow release without importing TensorFlow."""
from __future__ import annotations
import hashlib
import numpy as np

# Only length-delimited fields occur in this particular tf.train.Example schema.
# Called after validating official file length and full GCS MD5 in public_fetch.
def fields(b):
    i=0
    while i<len(b):
        tag=b[i];i+=1
        if tag & 7 != 2:raise ValueError("expected length-delimited field")
        n=shift=0
        while True:
            x=b[i];i+=1;n|=(x&127)<<shift;shift+=7
            if x<128:break
            if shift>35:raise ValueError("bad protobuf length")
        if i+n>len(b):raise ValueError("truncated example")
        yield tag>>3,b[i:i+n]
        i+=n


def records(path):
    with path.open('rb') as f:
        while True:
            header=f.read(12)
            if not header:
                return
            n=int.from_bytes(header[:8],'little')
            if len(header)!=12 or not 1_000_000<n<100_000_000:
                raise ValueError('unexpected TFRecord length')
            b=f.read(n)
            if len(b)!=n or len(f.read(4))!=4:
                raise ValueError('short TFRecord')
            out={}
            for _,v in fields(dict(fields(memoryview(b)))[1]):
                entry=dict(fields(v))
                key=bytes(entry[1]).decode()
                raw=dict(fields(dict(fields(entry[2]))[1]))[1]
                dtype='<i4' if key in ('cells','node_type') else '<f4'
                out[key]=np.frombuffer(raw,dtype=dtype)
            yield out


def cylinder_cases(d,split,trajectory):
    p=d['mesh_pos'].reshape(-1,2).astype('f8')
    kind=d['node_type']
    cells=d['cells'].reshape(-1,3)
    velocity=d['velocity'].reshape(600,len(p),2)
    pressure=d['pressure'].reshape(600,len(p))
    if len(kind)!=len(p) or not np.isin(kind,[0,4,5,6]).all():
        raise ValueError('unexpected cylinder node types')
    a,b,c=p[cells].transpose(1,0,2)
    area=.5*np.abs((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0])
    w=np.bincount(cells.ravel(),weights=np.repeat(area/3,3),minlength=len(p))
    xy=(p-p.min(0))/np.ptp(p,axis=0)
    rim=np.flatnonzero((kind==6)&(xy[:,1]>1e-5)&(xy[:,1]<1-1e-5))
    if len(rim)<16:
        raise ValueError('fewer than 16 distinct cylinder pressure nodes')
    wall=p[rim]
    center=np.linalg.lstsq(np.c_[2*wall,np.ones(len(wall))],(wall**2).sum(1),rcond=None)[0][:2]
    offsets=p-center
    radii=np.linalg.norm(offsets[rim],axis=1)
    radius=radii.mean()
    if np.ptp(radii)>radius*.02:
        raise ValueError('noncircular wall')
    phi=np.mod(np.arctan2(offsets[rim,1],offsets[rim,0]),2*np.pi)
    ring=rim[np.argsort(phi)]
    sensor=ring[np.arange(16)*len(ring)//16]
    inlet=np.flatnonzero(kind==4)
    public=np.r_[inlet,ring]
    if not len(inlet):
        raise ValueError('no inlet')
    x=np.zeros((len(public),8),'f4')
    x[:,:2]=xy[public]
    x[:len(inlet),2]=1
    x[len(inlet):,3]=1
    x[:,6]=radius
    # Fit current wake, not future: only t-31,...,t are available as pressure history.
    downstream,lateral=(offsets/(2*radius)).T
    wake=(kind==0)&(downstream>=1)&(downstream<=6)&(np.abs(lateral)<=1.5)
    universe=np.flatnonzero(kind==0) if split=='train' else np.flatnonzero(wake)
    # Training and validation sample 64 distinct queries. The test metric
    # integrates every wake node, even when a mesh has fewer than 64.
    if len(universe)<(1 if split=='test' else 64):
        raise ValueError('insufficient wake support')
    # Group by full geometry + inlet signature, to catch accidental overlap.
    identity=hashlib.sha256(d['mesh_pos'].tobytes()+velocity[:,inlet].tobytes()).hexdigest()
    group='cylinder-'+identity
    rng=np.random.default_rng(int(identity[:16],16))
    # 16 disjoint pressure windows with at least eight future frames left.
    times=31+35*np.arange(16)+rng.integers(0,4,size=16)
    for i,t in enumerate(times):
        x[:len(inlet),4:6]=velocity[t,inlet]
        x[:,7]=t/599
        ids=universe
        if split!='test':
            ids=rng.choice(ids,64,replace=False,p=w[ids]/w[ids].sum())
        yield f'{trajectory:04d}-{i:02d}',dict(
            x=x.copy(),sx=xy[sensor],sy=pressure[t-31:t+1,sensor].T,
            q=xy[ids],y=velocity[t,ids],y8=velocity[t+8,ids],
            group=group,w=w[ids] if split=='test' else np.ones(len(ids)),frame=int(t))


def cylinder(raw,emit):
    for split,name,n in [('train','train',1000),('val','valid',100),('test','test',100)]:
        count=0
        for i,d in enumerate(records(raw/'cylinder_flow'/(name+'.tfrecord'))):
            for key,sample in cylinder_cases(d,split,i):
                emit(split,key,**sample)
            count+=1
            if count%100==0:
                print('CY',split,count,flush=True)
        if count!=n:
            raise ValueError(f'expected {n} trajectories, found {count}')
    return {'sensor_count':16,'history':32,'geometry':'native cylinder pressure nodes',
            'frames':'16 disjoint history windows per trajectory; y8 is optional lead-8 target only'}
