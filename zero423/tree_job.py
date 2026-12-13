"""Isolate the CPU XGBoost runtime from PyTorch's OpenMP and CUDA libraries."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from xgboost import XGBRegressor
from episodes import View,digest


def save(path,payload):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,allow_nan=False,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,path)


def features(x,q):
    a=np.broadcast_to(x.reshape(len(x),1,-1),(*q.shape[:2],x.shape[1]*x.shape[2]))
    return np.concatenate((a,q),axis=-1).reshape(len(x)*q.shape[1],-1)


def evaluate(net,view):
    groups={}
    losses=[]
    for i in range(view.n):
        keep=view.mask[i] if view.mask is not None else slice(None)
        q=(view.q if view.q.ndim==2 else view.q[i])[keep]
        y=view.y[i,keep,0]
        x=view.observations(np.array([i]))
        pred=net.predict(features(x,q[None]))
        mse=float(np.mean((pred-(y-view.ym[0])/view.ys[0])**2))
        groups.setdefault(str(view.groups[i]),[]).append(mse)
        losses.append([mse])
    if view.stations is not None:
        from lake_metric import lake_scores
        result=lake_scores(np.asarray(losses),view.groups,view.stations,view.cells,view.ys)
        result['cases']=view.n
        return result
    per_group={k:[float(np.mean(v))] for k,v in groups.items()}
    e=float(np.sqrt(np.mean(list(per_group.values()))))
    return dict(error=e,physical_rmse=[float(e*view.ys[0])],groups=len(groups),cases=view.n,
                mse_by_group=per_group)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['fit','score'])
    p.add_argument('data',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('seed',type=int)
    p.add_argument('steps',type=int)
    a=p.parse_args()
    start=time.monotonic()
    a.folder.mkdir(exist_ok=True,parents=True)
    tr=View(a.data,'LK','train')
    path=a.folder/'best.ubj'
    name='LK-XGB-'+str(a.seed)
    net=XGBRegressor(n_estimators=min(350,a.steps),learning_rate=.055,max_depth=5,
        subsample=.85,colsample_bytree=.65,random_state=a.seed,n_jobs=1,tree_method='hist')
    if a.mode=='fit':
        data=tr.subset(np.arange(tr.n),0,None)
        net.fit(features(data['x'],data['q']),data['y'].reshape(-1))
        result=evaluate(net,View(a.data,'LK','val',tr))
        result.pop('mse_by_group')
        tmp=path.with_name('saving.ubj')
        net.save_model(str(tmp))
        os.replace(tmp,path)
        save(a.folder/'fit.json',dict(run=name,seed=a.seed,parameters=None,
                history=[dict(step=min(350,a.steps),validation=result)],checkpoint=path.name,
                sha256=digest(path),seconds=time.monotonic()-start,peak_bytes=None))
    else:
        rec=json.loads((a.folder.parent/'freeze.json').read_text('utf8'))['models'][name]
        if digest(path)!=rec['sha256']:raise ValueError('changed tree model')
        net.load_model(str(path))
        result=evaluate(net,View(a.data,'LK','test',tr))
        save(a.folder/'scores.json',dict(run=name,checkpoint_sha256=rec['sha256'],views={'test':result}))


if __name__=='__main__':main()
