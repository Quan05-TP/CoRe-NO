"""Verify individual development artifacts before creating aggregate tables."""
from pathlib import Path
import sys,csv,io,json
import numpy as np
from stage import sha

def alldata(p):
    cfg=json.loads(p.read_bytes())
    f=p.with_suffix('.npz')
    assert cfg['sha']==sha(f)
    return cfg,np.load(f,allow_pickle=False)
def publish(p,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if p.exists():assert s.getvalue()==p.read_text()
    else:
        with p.open('xb')as out:out.write(s.getvalue().encode())
    print('table',p,len(rows),sha(p),flush=True)

def summary(root):
    rows=[]
    for file in sorted((root/'inverse').glob('*.json')):
        j,z=alldata(file)
        assert len(z['relative'])==171
        assert abs(z['relative'].mean()-j['relative'])<1.e-6
        z.close()
        assert ('clock' in j['method'] and 245.<=j['elapsed']<250.) or ('steps' in j['method'] and j['steps']==5600)
        rows.append({k:j[k]for k in ('method','seed','relative','steps','elapsed','setup','load','inference','parameters','peak','sha')})
    assert len(rows)==len({(r['seed'],r['method'])for r in rows})==32
    assert {r['seed']for r in rows}=={45177,87211}
    publish(root/'inverse'/'summary.csv',rows)

def stress(root):
    labels=[]
    methods=['reference','corrected_reference','gainshift','clock','profile','shuffled','penalty','matched']
    for f in sorted((root/'stress').glob('*.json')):
        cfg,z=alldata(f)
        assert len(cfg['records'])==24
        out=dict(shift=f.stem)
        for k in methods:
            arr=[]
            for seed in [141831,67303,116177]:
                v=z[f'{k}_{seed}']
                assert len(v)==171 and np.isfinite(v).all()
                m=next(i for i in cfg['records'] if i['method']==k and i['seed']==seed)
                assert abs(v.mean()-m['relative'])<1.e-6
                arr.append(v)
            out[k]=round(float(np.stack(arr).astype('float64').mean()),8)
        for meas in ('timing','gain'):
            delta=z[meas].astype('float64')
            out[meas+'_rms']=round(float(np.mean(delta**2)**.5),8)
            out[meas+'_err']=round(float(np.mean((delta-z['estimated_'+meas])**2)**.5),8)
        if f.stem=='identity':
            print('identity recompilation max abs deviation',max(m.get('identical_max',0.) for m in cfg['records']))
        z.close()
        out['sha']=cfg['sha']
        labels.append(out)
    assert len(labels)==8
    publish(root/'stress'/'summary.csv',labels)

if __name__=='__main__':
    home=Path(sys.argv[1])
    summary(home)
    stress(home)
