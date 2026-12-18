"""SC | disjoint PWR subchannel virtual sensing adapted from MIMONet.

Source https://zenodo.org/records/21986357 (MIMONet.zip, CC BY-NC 4.0 data)
Paper https://doi.org/10.1038/s41467-026-77463-7
Raw paths Subchannel/data/{training,share,test}. This is a custom scalar
temperature-rise task. Channel 1 (zero-based) of the stored CFD tensor is
temperature. The 4,000 development cases are repartitioned by a fixed
digest into 3200/800. The official 1000 test cases remain separate.

UNIFIED_SC_ROOT must point to the compact development and public-input
directory produced by prepare(). No test labels belong there. The separate
UNIFIED_SC_SCORE directory is mounted only by a post-commit evaluator.
Input x is (z/H,0,q(z),T_in,v_in), with one sine profile and two scalars.
The target is T-T_in in K, removing the trivial dominant inlet offset.
Normalized transverse q and uniform node weights give a sampled node mean,
not an area integral. The 144 center sites approximate a 12x12 square via
a unique assignment to real CFD nodes; no response is interpolated.
"""
from __future__ import annotations

import hashlib
import os
import io
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TASKS = ('SC',)
SPLITS = ('train','val','test')
COUNTS = (3200,800,1000)
X_DIM,F_DIM = 5,6
SOURCE = {
    'trunk_input.npz':'e4e5ce1f87bc0adb594843fb03c92a983ee751102975f9cbdbd7a9e3c2135c3c',
    'train_branch_input.npz':'21f7475985547c21401411c97c0aad60cb58ef3cf53eae01f78c9414c70046de',
    'test_branch_input.npz':'a8fbbe938d1f1f8301d0b52ea0abd225b15dd2cfad510f0a5d1228c447f4802b',
    'train_target.npz':'618d9076f669afe86701a2c01684ea75286c4b2423f6635e633253ac84e9068f',
}


def _check(ok,msg):
    if not ok:
        raise ValueError(msg)


def _order(n,tag):
    return np.array(sorted(range(n),key=lambda i:hashlib.sha256(
        f'SC-v1|{tag}|{i}'.encode()).digest()))


def _cases(split):
    if split=='test':
        return _order(1000,'official-test')
    order = _order(4000,'development')
    return order[:3200] if split=='train' else order[3200:]


def _sites(q,split,index):
    center = np.max(np.abs(q-.5),axis=1) < 1./6.
    if split=='train':
        pool = np.flatnonzero(~center)
        return np.stack([np.random.default_rng([17691,int(i)]).choice(
            pool,80,replace=False) for i in index])
    core = np.flatnonzero(center)
    axis = (np.arange(12)+.5)/36.+1./3.
    grid = np.stack(np.meshgrid(axis,axis,indexing='ij'),-1).reshape(144,2)
    cost = ((grid[:,None]-q[core])**2).sum(2)
    rows,cols = linear_sum_assignment(cost)
    _check(len(rows)==144,'insufficient center nodes')
    return np.broadcast_to(core[cols],(len(index),144))


def _raw(path,name):
    file = path/name
    _check(not file.is_symlink() and hashlib.sha256(file.read_bytes()).hexdigest()==SOURCE[name],
           'unexpected official source '+name)
    with np.load(file,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def prepare(raw,out):
    """Compile train/val only. Does not inspect or require any test targets."""
    raw,out = Path(raw),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    xy = _raw(raw,'trunk_input.npz')['trunk']
    q = ((xy-xy.min(0))/np.ptp(xy,axis=0)).astype('f4')
    _check(q.shape==(1733,2) and len(np.unique(q,axis=0))==1733,'bad shared mesh')
    def drive(part):
        a = _raw(raw,part+'_branch_input.npz')
        return np.column_stack((a['func_params'],a['stat_params'])).astype('f4')
    dev,held = drive('train'),drive('test')
    all_x = np.concatenate((dev,held))
    _check(all_x.shape==(5000,102) and np.isfinite(all_x).all() and
           (all_x[:,-1]>0).all() and len(np.unique(all_x,axis=0))==5000,
           'invalid or duplicate operating conditions')
    np.savez_compressed(out/'drivers.npz',q=q,dev=dev,held=held)
    y = _raw(raw,'train_target.npz')['target']
    _check(y.shape==(4000,3,1733),'unexpected training response')
    for split in ('train','val'):
        idx = _cases(split)
        ids = _sites(q,split,idx)
        rise = (y[idx[:,None],1,ids]-dev[idx,-2: -1]).astype('f4')
        _check(np.isfinite(rise).all(),'invalid temperature')
        np.savez_compressed(out/(split+'.npz'),rise=rise,ids=ids.astype('i4'))


def _features(x,q):
    """Plug-flow heat balance plus a clipped logarithmic wall resistance.

    These are approximate priors, not the Fluent solver. Model assumptions
    include the half-height section, 4 MJ/m^3/K heat capacity, a hydraulic
    slab of thickness area / heated perimeter, and u_tau / U = 0.035.
    The geometry parameters approximate the published transverse mesh.
    The first three columns refine *both* axial quadrature and wall grids.
    The other columns are a wider wall cutoff, an attenuated anomaly, and
    a well-mixed balance. All six depend on external x and q alone.
    """
    pitch,radius = .0126,.00475
    depth = (pitch**2-np.pi*radius**2)/(2*np.pi*radius)
    gap = np.linalg.norm(pitch*(.5-np.abs(q.astype(float)-.5)),axis=-1)-radius
    gap = np.clip(gap,0.,depth)
    z = x[0,:,0].astype(float)
    flux = x[:,:,2].astype(float)
    capacity_flux = 4.e6*x[:,:1,4].astype(float)
    def at(t):
        j = np.clip(np.searchsorted(z,t),1,len(z)-1)
        u = (t-z[j-1])/(z[j]-z[j-1])
        return (1-u)*flux[:,j-1]+u*flux[:,j]
    def estimate(n,cutoff):
        # Integrate the known forcing from the entrance to the assumed section.
        z_mid = (np.arange(n)+.5)*.5/n
        bulk = .4*at(z_mid).mean(1,keepdims=True)/(capacity_flux*depth)
        resistance = at(np.array([.5]))/(.4*.035*capacity_flux)
        grid = depth*np.linspace(0.,1.,n+1)**2
        loglaw = np.log((depth+cutoff)/(grid+cutoff))
        loglaw -= ((loglaw[1:]+loglaw[:-1])*.5*np.diff(grid)).sum()/depth
        rise = bulk+resistance*np.interp(gap,grid,loglaw)
        return rise,np.broadcast_to(bulk,gap.shape)
    fine,bulk = estimate(64,3.e-6)
    return np.stack((fine,estimate(16,3.e-6)[0],estimate(4,3.e-6)[0],
                     estimate(16,3.e-5)[0],.5*(bulk+fine),bulk),axis=-1).astype('f4')


def _location(key):
    path = os.environ.get(key)
    _check(bool(path),key+' must be a prepared directory')
    return Path(path)


def _inputs(task,split,seed,count):
    _check(task in TASKS and split in SPLITS,'unknown SC task or split')
    _check(type(seed) in (int,np.int32,np.int64) and 0<=seed<2**32 and
           type(count) in (int,np.int32,np.int64) and 0<count<=COUNTS[SPLITS.index(split)],
           'invalid seed or panel size')
    # Data order and observed source locations are fixed across model seeds.
    idx = _cases(split)[:count]
    with np.load(_location('UNIFIED_SC_ROOT')/'drivers.npz',allow_pickle=False) as data:
        xy = data['q']
        source = data['held' if split=='test' else 'dev'][idx]
    sites = _sites(xy,split,idx)
    q = xy[sites]
    x = np.zeros((count,100,X_DIM),'f4')
    x[:,:,0] = np.linspace(0.,1.,100)
    x[:,:,2] = source[:,:100]
    x[:,:,3:5] = source[:,None,100:102]
    f = _features(x,q)
    group = np.array(['SC-'+hashlib.sha256(r.astype('<f4').tobytes()).hexdigest()
                      for r in source])
    _check(np.isfinite(f).all() and len(set(group))==count,'bad SC drivers')
    return dict(x=x,q=q,w=np.full(q.shape[:2],1./q.shape[1],'f4'),f=f,group=group),idx,sites


def inputs(task,split,seed,count):
    """Pure prediction interface. Only drivers.npz is opened."""
    return _inputs(task,split,seed,count)[0]


def generate(task,split,seed,count):
    """Do not provision UNIFIED_SC_SCORE until every forecast is committed."""
    batch,idx,sites = _inputs(task,split,seed,count)
    if split=='test':
        raw = (_location('UNIFIED_SC_SCORE')/'test_target.npz').read_bytes()
        _check(len(raw)==36809283 and zlib.crc32(raw)==80517100,'wrong official test archive')
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            y = z['target']
            _check(y.shape==(1000,3,1733),'wrong official test layout')
            rise = y[idx[:,None],1,sites]-batch['x'][:,:1,3]
    else:
        with np.load(_location('UNIFIED_SC_ROOT')/(split+'.npz'),allow_pickle=False) as z:
            _check(np.array_equal(sites,z['ids'][:count]),'inconsistent SC source sites')
            rise = z['rise'][:count]
    _check(rise.shape==sites.shape and np.isfinite(rise).all(),'bad SC labels')
    return dict(batch,y=rise[...,None].astype('f4'))
