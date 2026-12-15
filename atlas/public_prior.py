"""Legacy source views, weather exclusion and the expanded AR wall panel."""
from __future__ import annotations
import json
import numpy as np
from zero423 import other_data as z

SPLITS=('train','val','test')


def _old(folder):
    report=json.loads((folder/'provenance.json').read_text(encoding='utf8'))
    if (report.get('diagnostic') or report.get('task')!=folder.name or
            not report.get('source_sha256')):
        raise ValueError('expected non-diagnostic zero423 release with source hashes')
    for part in SPLITS:
        if z.digest(folder/(part+'.npz'))!=report['splits'][part]['sha256']:
            raise ValueError(f'legacy hash mismatch: {folder}/{part}')
    return dict(prior_sha256=z.digest(folder/'provenance.json'),sources=report['source_sha256'])


def mimo(key,folder,emit):
    report=_old(folder)
    source_n,test_n,c,t=(42,841,3,90) if key=='LDC' else (40,627,4,100)
    for part in SPLITS:
        with np.load(folder/(part+'.npz'),allow_pickle=False) as f:
            x,q,y,g=(f[name] for name in ('x','q','y','group'))
        if (q.shape!=(test_n if part=='test' else source_n,2) or
            y.shape!=(len(g),len(q),c) or x.shape!=(len(g),t,3 if key=='LDC' else 5)):
            raise ValueError('unexpected MIMONet view')
        center=np.max(np.abs(q-.5),axis=-1)<=np.sqrt(.2)/2
        if not np.all(center==(part=='test')):
            raise ValueError('permanent center holdout violated')
        blocks=np.array_split(np.argsort(np.arctan2(q[:,1]-.5,q[:,0]-.5)),4)
        for i,group in enumerate(g):
            idx=blocks[i%4] if part=='val' else np.arange(len(q))
            emit(part,f'{i:05d}',group=str(group),x=np.pad(x[i],((0,0),(0,8-x.shape[-1]))),
                 q=q[idx],y=y[i,idx],w=np.ones(len(idx)))
    return dict(report,quadrature='node means',validation='rotating contiguous angular block of visible outer labels')


def lake(folder,emit):
    report=_old(folder)
    # Preserve the historical test fold. Exclude a complete earlier object when
    # ANY of its associated weather cells overlaps a later retained split.
    reserved=set()
    entities=set()
    details={}
    for part in reversed(SPLITS):
        with np.load(folder/(part+'.npz'),allow_pickle=False) as f:
            x,q,y,g,cell,prof,station=(f[name] for name in
                ('x','q','y','group','weather_cell','profile_id','station_group'))
            mask=f['mask'] if 'mask' in f else np.ones(q.shape[:2],bool)
        if x.shape[1:]!=(90,11) or (part!='test' and not (mask.all() and q.shape[1]==3)):
            raise ValueError('expected Lake source view with three labels')
        if entities.intersection(g):
            raise ValueError('legacy Lake entities overlap')
        left_out=set(g[np.isin(cell,list(reserved))])
        keep=~np.isin(g,list(left_out))
        reserved.update(cell[keep])
        entities.update(g)
        details[part]=dict(removed_entities=len(left_out),retained_entities=len(set(g[keep])),
                           retained_weather_cells=len(set(cell[keep])))
        for i in np.flatnonzero(keep):
            z0=x[i]
            loc=np.r_[.5,.5,z0[0,8:11],0.,0.,0.]
            idx=np.flatnonzero(mask[i])
            emit(part,f'{i:06d}',x=np.vstack([z0[:,:8],loc]),q=q[i,idx],
                 y=y[i,idx],w=np.ones(len(idx)),group=f'cell-{cell[i]}',
                 entity=str(g[i]),profile=int(prof[i]),station=int(station[i]))
    if details['test']['retained_entities']!=67 or details['test']['retained_weather_cells']!=58:
        raise ValueError('unexpected historical Lake cohort')
    return dict(report,weather=details,scope='existing retrospective cohort only; no new external cohort')


def air_candidates(path,x):
    surf=z.air_piece(path)
    p=np.asarray(z.vtk_array(surf,'Points','Points')[:,:2],dtype=float)
    normals=np.asarray(z.vtk_array(surf,'PointData','Normals')[:,:2],dtype=float)
    pressure=z.vtk_array(surf,'PointData','p').reshape(-1)
    _,rows,taps=z.wall_tokens(p,normals,x[0,3:5],True)
    if not np.allclose(x[rows,8],pressure[taps]):
        raise ValueError('AR taps do not match surface')
    # Double the panel without changing the old eight sensors on either side.
    # The second tap in each pair is an unused native wall position nearest
    # the midpoint of the old adjacent taps in arclength order.
    chosen=np.empty(32,dtype=int)
    chosen[::2]=taps
    seen={tuple(v) for v in z.air_xy(p[taps]).astype('f4')}
    from scipy.spatial import cKDTree
    # Use the same physical coordinate transform as the 240 geometry tokens.
    xy=z.air_xy(p).astype('f4')
    nearest=cKDTree(xy).query(x[:,:2])[1]
    for i,row in enumerate(rows):
        side=(row//120)*120
        target=min(side+119,row+8)
        for idx in sorted(range(side,side+120),key=lambda j:abs(j-target)):
            t=int(nearest[idx])
            pos=tuple(xy[t])
            if pos not in seen:
                chosen[2*i+1]=t
                seen.add(pos)
                break
        else:
            raise ValueError('insufficient unique AirfRANS surface locations')
    if len(seen)!=32:
        raise ValueError('AR sensor collision')
    return xy[chosen],pressure[chosen,None]


def air(raw,emit):
    manifest=raw/'manifest.json'
    parts=z.air_partition(json.loads(manifest.read_text(encoding='utf8')),'AR')
    inputs={}
    for part,names in parts.items():
        for i,name in enumerate(names):
            if not name.isascii() or '/' in name or chr(92) in name:
                raise ValueError('unexpected case ID')
            surface=raw/name/(name+'_aerofoil.vtp')
            volume=raw/name/(name+'_internal.vtu')
            inputs[name]=[z.digest(surface),z.digest(volume)]
            x,q,y,w,core,wall,geometry=z.air_mesh(raw,name,'AR',part)
            sx,sy=air_candidates(surface,x)
            # Clear all old flags and values before presenting geometry.
            x=x[:,:8].copy()
            x[:,7]=0
            idx=np.arange(len(q))
            if part=='test':
                idx=np.flatnonzero(core & ~wall)
            elif part=='val':
                gap=np.maximum(np.abs(q*np.array([8.,4.])-[3.5,2.])-[1.,.3],0)
                idx=np.argsort((gap**2).sum(1))[:64]
            emit(part,f'{i:04d}',group=name,x=x,sx=sx,sy=sy,q=q[idx],y=y[idx],
                 w=w[idx],geometry=geometry)
            if i%100==0:
                print('AR',part,i,flush=True)
    return dict(sources=inputs,manifest_sha256=z.digest(manifest),sensor_count=32,
                main='original sixteen even-indexed taps',validation='nearest 64 outer probes',
                test='area-weighted nonwall core only')
