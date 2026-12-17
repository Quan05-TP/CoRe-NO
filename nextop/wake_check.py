"""Post-score stress test of wake extrapolation. Invoke once for each slot 0..7.
Fixed updates per trainable head. The test objects have already been inspected.
No target sensor. All checkpoints and predictions are committed before scoring.
"""
from pathlib import Path
import argparse
import hashlib
import json
import time
import io

import numpy as np
import torch
from torch import nn

from nextop import data, runner as r, public_replay as replay, holdout as h
from nextop.audit import require, sha


SEEDS = [71, 101, 131, 151, 173, 197, 211, 233]
ARMS = ('Flow', 'Tether', 'Clip', 'Propagate')
STEPS = 2048


class Tether(nn.Module):
    """Control a neural correction by the observed design leverage of the query.

    Ridge and both neural heads share the 58 flow features. Clip uses the
    same initialization and residual target but omits the leverage taper.
    """
    def __init__(self, train, gated):
        super().__init__()
        self.base = r.Fit(train,'FlowRidge').to(train['x'].device)
        self.head = r.Fit(train,'Flow').model.head.to(train['x'].device)
        self.gated = gated
        with torch.no_grad():
            d = self.base.encode(r.visible(train))
            f = d['features'].flatten(0,1).double()
            w = train['w'].reshape(-1,1).double()/len(train['x'])
            H = f.T@(w*f)+.0001*torch.eye(f.size(-1),device=f.device,dtype=f.dtype)
            L = torch.linalg.cholesky(H)
            self.register_buffer('whiten', torch.linalg.inv(L.T).float())
            scores = (f.float()@self.whiten).norm(dim=-1)
            self.register_buffer('limit', torch.quantile(scores,.95).clamp_min(.001))
            self.register_buffer('sd', (w*f.square()).sum(0).sqrt().clamp_min(.01).float())

    @torch.no_grad()
    def encode(self, batch):
        d = self.base.encode(batch)
        f = d['features']
        leverage = (f@self.whiten).norm(dim=-1,keepdim=True)
        gate = (self.limit/leverage.clamp_min(.001)).clamp_max(1.).square()
        return dict(f=(f/self.sd).clamp(-4.,4.), mean=self.base(d)['mean'],
                    amp=d['scale']*(gate if self.gated else 1.))

    def cache(self, train):
        return self.encode(r.visible(train))

    def forward(self, d):
        return {'mean':d['mean']+d['amp']*self.head(d['f']).tanh()}


def fit(train, arm, seed):
    device = train['x'].device
    r.seed_all(seed)
    r.sync(train['x'])
    start = time.perf_counter()
    m = (Tether(train,arm=='Tether') if arm in ('Clip','Tether') else r.Fit(train,arm)).to(device)
    params = list(m.parameters())
    if params:
        b = m.cache(train)
        rng = torch.Generator(device=device).manual_seed(seed+391)
        opt = torch.optim.AdamW(params, lr=.0003)
        for i in range(STEPS):
            opt.param_groups[0]['lr'] = .0003*min(1.,(i+1)/25)*(.55+.45*np.cos(np.pi*i/STEPS))
            ix = torch.randint(len(train['x']),(16,),device=device,generator=rng)
            opt.zero_grad(set_to_none=True)
            out = m(r.take(b,ix))
            loss = r.error(out,train['y'][ix],dict(cm=train['cm'][ix],w=train['w'][ix])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
    r.sync(train['x'])
    return m, time.perf_counter()-start, STEPS if params else 0


def plan(t):
    return (*ARMS,'PanelDirect') if t=='AR' else ARMS


def forecast(slot, root, out, seal, sha256):
    lock = replay._open(seal,sha256)
    require(0<=slot<8 and torch.cuda.device_count()==1, 'one GPU per repeat')
    seed = SEEDS[slot]
    dst = Path(out)/str(slot)
    dst.mkdir(parents=True, exist_ok=False)
    records = {}
    for t in ('AR','CY'):
        a,v,meta = data.get_data(root,t,'cuda',train_count=512,val_count=96)
        require(meta==lock['panels'][t], 'changed train panel')
        rows,query = replay._panel(root,t,meta,False)
        inputs = r.visible(data._packed(query,data.episodes.scales(rows),'cuda'))
        arms = plan(t)
        k = slot % len(arms)
        for arm in [*(arms[k:]+arms[:k]),*(['FlowRidge'] if slot==0 else [])]:
            model,seconds,steps = fit(a,arm,seed)
            key = f'{t}.{arm}.{seed}'
            err = r.score(r.predict(model,r.visible(v)),v)
            path = dst/(key+'.npy')
            y = r.predict(model,inputs)
            np.save(path,y.cpu().numpy(),allow_pickle=False)
            weights = dst/(key+'.pt')
            torch.save(model.state_dict(),weights)
            records[key] = dict(seconds=seconds,steps=steps,input=h._input_pin(query),
                                val=float(np.mean(err)),forecast=sha(path.read_bytes()),
                                weights=sha(weights.read_bytes()))
            print(key,steps,round(seconds,3),round(np.mean(err),5),flush=True)
            del model
    return h._write(dst/'forecasts.json',dict(records=records,seal=sha256,
                    code=sha(Path(__file__).read_bytes())))


def commit(out, seal, sha256, **kw):
    replay._open(seal,sha256)
    results = {}
    for slot,seed in enumerate(SEEDS):
        p = Path(out)/str(slot)
        doc,token = h._json(p/'forecasts.json')
        require(doc['code']==sha(Path(__file__).read_bytes()) and doc['seal']==sha256,'source change')
        expect = {f'{t}.{m}.{seed}' for t in ('AR','CY') for m in
                  (*plan(t),*(['FlowRidge'] if not slot else []))}
        require(set(doc['records'])==expect,'incomplete or unexpected arm')
        for key,item in doc['records'].items():
            require(item['steps']==(0 if '.FlowRidge.' in key else STEPS),'wrong budget')
            for suffix,field in (('.npy','forecast'),('.pt','weights')):
                require(sha(h._raw(p/(key+suffix)))==item[field],'artifact mismatch')
        results[str(slot)] = token
    return results


def score(root, out, seal, sha256, digest):
    lock = replay._open(seal,sha256)
    folder = Path(out)
    doc,_ = h._json(folder/'commit.json',digest)
    require(doc==commit(out,seal,sha256),'changed predictions')
    results = {}
    for t in ('AR','CY'):
        rows,q = replay._panel(root,t,lock['panels'][t],True)
        truth = data._packed(q,data.episodes.scales(rows),'cpu')
        for slot in range(8):
            p = folder/str(slot)
            obj,_ = h._json(p/'forecasts.json',doc[str(slot)])
            for key,item in obj['records'].items():
                if not key.startswith(t+'.'):
                    continue
                raw = h._raw(p/(key+'.npy'))
                require(item['input']==h._input_pin(q) and sha(raw)==item['forecast'],'wrong query')
                y = torch.from_numpy(np.load(io.BytesIO(raw),allow_pickle=False))
                results[key] = dict(item,errors=r.score(y,truth))
    return h._write(folder/'scores.json',dict(commit=digest,records=results))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['forecast','commit','score'])
    p.add_argument('--slot',type=int)
    p.add_argument('--root',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--seal',required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--digest')
    a = vars(p.parse_args())
    action, digest, slot = a.pop('action'), a.pop('digest'), a.pop('slot')
    if action=='forecast':
        print(forecast(slot,**a))
    elif action=='commit':
        print(h._write(Path(a['out'])/'commit.json',commit(**a)))
    else:
        print(score(digest=digest,**a))
