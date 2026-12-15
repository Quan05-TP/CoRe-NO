"""Single-case inference. Paired held-out outcomes are only joined for scoring."""
from types import SimpleNamespace
import numpy as np
import torch
import engine
from engine import View, load, to_tensor, require, scores, digest
from intervention.train import AIR, LINEAR, ARMS, CFG, module
from intervention import spectral
from universal.fit import construct
from universal.guard import Guard
from universal.evaluate import ordinary
from followup import panel
from followup.geometry import Geometry
from followup.spatial import Spatial


def restore(path,receipt,device):
    require(digest(path)==receipt['sha256'],'changed checkpoint')
    return torch.load(path,map_location=device,weights_only=True)


class Fields:
    def __init__(self,tr,nets,device,prior=None):
        self.tr,self.nets,self.device,self.prior=tr,nets,device,prior

    def fields(self,x,q):
        result={name:net(x,q) for name,net in self.nets.items()}
        if self.prior is not None:
            result['Guarded']=self.prior.fields(x,q)['Guarded']
        return result


def airfoil(data,tr,nets,device):
    # Historical and current comparisons use exactly the same pressure rule.
    base=data/tr.task/'test'
    d={k:np.load(base/(k+'.npy'),mmap_mode='r',allow_pickle=False)
       for k in ('x','q','y','mask','core','group','wall','weight')}
    ids=d['group'].astype(str)
    require(not set(ids).intersection(tr.groups.astype(str)), 'source overlap')
    mu,scale=[to_tensor(a,device) for a in (tr.ym,tr.ys)]
    sums={k:[] for k in nets}
    nodes=0
    for i in range(len(ids)):
        sel=d['mask'][i]&d['core'][i]
        require(sel.any() and not (sel & d['wall'][i]).any(), 'invalid core region')
        raw=d['x'][i:i+1].copy()
        x=(raw-tr.xm)/tr.xs
        x[...,8]*=x[...,7]
        x=to_tensor(x,device)
        sol=panel.solve(torch.tensor(raw,dtype=torch.double,device=device))
        w=torch.tensor(d['weight'][i,sel],device=device,dtype=torch.double)
        q=to_tensor(d['q'][i,sel],device)
        y=(to_tensor(d['y'][i,sel],device)-mu)/scale
        nodes+=len(q)
        agg={k:0 for k in nets}
        for pos in range(0,len(q),16384):
            sl=slice(pos,pos+16384)
            loc=q[None,sl]
            phys=panel.predict(sol,loc.double())[0]
            pressure=((phys[1:2]-mu[:3])/scale[:3]).float()
            for name,net in nets.items():
                p=torch.cat((pressure,net(x,loc)[...,3:]),-1)[0]
                agg[name]=agg[name]+((p-y[sl]).double().square()*w[sl,None]).sum(0)
        for name,v in agg.items():
            sums[name].append((v/w.sum()).cpu().numpy())
    require(nodes=={'AA':28342592,'AG':75159811,'AR':71585763}[tr.task], 'wrong core size')
    return {k:dict(scores(v,ids,tr.ys),nodes=nodes) for k,v in sums.items()}


def thermal(old,prior,root,tr,nets,seed,device):
    args=SimpleNamespace(**CFG)
    rec=load(prior/'freeze.json')['models'][f'CH-{seed}']
    field,_=construct(tr,prior/'runs',args,device,seed,frozen=rec)
    field.set_weights(rec['calibration'])
    model=Fields(tr,nets,device,Guard(field))
    historical={}
    args.support=4
    for name in ('CF','NP'):
        rid=f'CH-{name}-{seed}'
        net=engine.make(dict(method=name,task='CH'),tr,args,device)
        ck=load(prior/'design.json')['historical'][rid]
        net.load_state_dict(restore(old/'results'/rid/'best.pt',dict(sha256=ck),device))
        historical[name]=net.eval()
    out={}
    for key in ('test','test_2x','test_4x','test_pre'):
        view=View(root/'blind-data','CH',key,tr)
        # All examples of a pair are individually predicted. No cross-test context.
        methods=ordinary(model,view)
        if key=='test':
            inside=(view.q[:,1]>=.375)&(view.q[:,1]<.625)
            require(inside.sum()*4==view.Q and not ((tr.q[:,1]>=.375)&(tr.q[:,1]<.625)).any(),'probe inside center')
            view.mask=np.broadcast_to(inside,(view.n,view.Q))
            out['center']=ordinary(model,view)
            for r in out['center'].values():
                r.pop('thermal')
            view.core,view.mask=view.mask,None
        for name,net in historical.items():
            engine.seed_all(seed)
            result=engine.evaluate(net,tr,view,args,device,seed,final=True)
            if key=='test':
                out['center'][name]=result.pop('core')
            methods[name]=result
        # Family RMS values for the zero-change counterfactual.
        truth=view.y.astype(np.float64)
        require(np.array_equal(view.groups[::2],view.groups[1::2]), 'broken command pairs')
        signal=((truth[::2]-truth[1::2])**2).mean((1,2))
        for row in methods.values():
            row['thermal']['signal_by_family']=dict(zip(view.groups[::2].astype(str),signal.tolist()))
        out[key]=methods
    return out


@torch.no_grad()
def score(old,prior,root,task,seed,receipt,device):
    data=old/'data'
    run=root/'runs'/f'{task}-{seed}'
    states={a:restore(run/(a+'.pt'),receipt['arms'][a],device) for a in ARMS}
    if task in LINEAR:
        x,_,ids=spectral.source(data/task/'train.npz')
        out={}
        with np.load(data/task/'test.npz',allow_pickle=False) as f:
            xt,y,g=f['x'],f['y'],f['group'].astype(str)
            require(len(g)==len(set(g))==256 and not set(g).intersection(ids),'wrong RPB test set')
            for arm,state in states.items():
                for v,row in spectral.evaluate(state,xt,y,g,device).items():
                    out.setdefault(v,{})[arm]=row
        return out
    tr=View(data,task,'train')
    nets={}
    for arm,state in states.items():
        net=module(task).build(tr,CFG['width'],arm=='Paired').to(device)
        net.load_state_dict(state)
        nets[arm]=net.eval()
    if task in AIR:
        result=airfoil(data,tr,nets,device)
        prior_gf=old/'results'/f'{task}-GF-{seed}'/'scores.json'
        baseline=load(prior_gf)['views']['test']['core']['mse_by_group']
        pressure=result['Direct']['mse_by_group']
        keys=sorted(pressure)
        require(keys==sorted(baseline),'wrong GF split')
        rows=[np.asarray(pressure[g][:3]+[baseline[g][3]]) for g in keys]
        result['Pressure+GF']=dict(scores(rows,keys,tr.ys),historical_sha256=digest(prior_gf))
        return {'test':result}
    if task=='CH':
        nets['PhysicsOnly']=module(task).build(tr,CFG['width'],False).to(device).eval()
        return thermal(old,prior,root,tr,nets,seed,device)
    view=View(data,task,'test',tr)
    if task=='HX':
        nets['IDWRidge']=Spatial(tr,simple=True).eval().to(device)
    result=ordinary(Fields(tr,nets,device),view)
    if task=='LDC':
        y=Geometry(tr).predict(view.observations(slice(None)),view.q)
        loss=((y-(view.y-tr.ym)/tr.ys).astype('f8')**2).mean(1)
        result['Geometry']=scores(loss,view.groups,tr.ys)
    if task=='LK':
        args=SimpleNamespace(**CFG)
        net=engine.make(dict(method='MIMO',task='LK'),tr,args,device)
        folder=old/'results'/f'LK-MIMO-{seed}'
        net.load_state_dict(restore(folder/'best.pt',load(folder/'fit.json'),device))
        result['MIMO']=engine.evaluate(net,tr,view,args,device,seed,final=True)
    return {'test':result}
