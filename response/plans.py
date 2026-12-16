"""Generate versioned, predeclared schedules. No adaptive selection on test metrics."""
import argparse
from pathlib import Path
import json

PUBLIC = ('AR','HX','CY','LDC','PO','EL')
EXPERT = dict(AR='PressureGF', CY='MGN_history', LDC='RotationDirect',
              HX='IDWRidge', EL='XGAOT', PO='XRIGNO', Lake='LakeDirect')
SEEDS = (13,29,47,71,101)


def row(task, arm, seed, track='single', budget='time', seconds=900, steps=3000,
        val_cases=128, checks=5, domains=None, targets=None, batch_size=8):
    model = dict(NoTrend='Response', PairAttention='PairTNP', TNPmse='TNP',
                 GaussianMSE='GlobalGaussian').get(arm, arm)
    objective = 'native' if arm in ('GlobalGaussian','TNP') else 'mse'
    return dict(id=f'{track}.{task}.{budget}.{arm}.{seed}', task=task, seed=seed, model=model,
                track=track, arm=arm, objective=objective, config='C', lr=.001,
                anchor=arm!='NoTrend', domains=list(domains or [task]), targets=list(targets or [task]),
                budget=budget, seconds=seconds, steps=steps if budget=='steps' else 10**7,
                val_cases=val_cases, validation_count=checks, batch_size=batch_size, support_count=16)


def suite(which):
    if which == 'local':
        for task, arms in [('AR',['Response','Direct','TNP','GlobalGaussian','TNPmse','GaussianMSE']),
                           ('HX',['Response','NoTrend','IDWRidge']),
                           ('LDC',['Response','TNP']), ('Lake',['Response','LakeDirect'])]:
            for arm in arms:
                yield row(task,arm,13,budget='time',seconds=25,checks=3,val_cases=64)
        for arm in ('Response','PairAttention','Unpaired','DriverRidge','DriverPRESS'):
            if arm in ('DriverRidge','DriverPRESS'):
                yield row('HX',arm,13,'transfer','time',seconds=360,checks=1,
                          domains=['LDC','AR'],targets=['HX'],val_cases=16,batch_size=4)
                continue
            yield row('HX',arm,13,'transfer','steps',seconds=360,steps=200,checks=2,
                      domains=['LDC','AR'],targets=['HX'],val_cases=16,batch_size=4)
        return
    if which != 'cluster':
        raise ValueError(which)
    for seed in SEEDS:
        for t in (*PUBLIC,'Lake'):
            arms = ['Response','TNP','GlobalGaussian','GINO','FNO',EXPERT[t]]
            if t in ('AR','CY'):
                arms += ['Direct','NoInnovation','TNPmse','GaussianMSE']
            if t in ('HX','LDC','Lake','AR'):
                arms += ['NoTrend']
            if t in ('HX','LDC'):
                arms += ['DeepONet','MIMONet']
            if t=='Lake':
                arms += ['ClimateRidge']
            for a in arms:
                yield row(t,a,seed)
        for arm in ('Response','TNP','GlobalGaussian','GINO','Direct'):
            yield row('public6',arm,seed,'joint',seconds=1500,domains=PUBLIC,targets=PUBLIC)
        for t in PUBLIC:
            for a in ('Response','Unpaired','PairAttention','Direct','TNP','GlobalGaussian','DriverRidge','DriverPRESS'):
                yield row(t,a,seed,'transfer',seconds=1200,batch_size=6,
                          domains=[s for s in PUBLIC if s!=t],targets=[t],val_cases=48)
        for t in ('AR','CY','HX','LDC'):
            arms=['Response','GlobalGaussian','TNP',EXPERT[t]]
            if t in ('AR','CY'):
                arms.extend(['Direct','NoInnovation'])
            for a in arms:
                yield row(t,a,seed,budget='steps',seconds=3600,steps=3000)


def plan(name):
    rows = list(suite(name))
    ids = {r['id'] for r in rows}
    if len(ids)!=len(rows):
        raise ValueError('duplicate ID')
    return dict(version=1, study=name, evaluation='frozen' if name=='cluster' else 'validation',
                rows=rows)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study',choices=['local','cluster'])
    p.add_argument('path',type=Path)
    args = p.parse_args()
    spec=plan(args.study)
    args.path.write_text(json.dumps(spec,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print(len(spec['rows']), 'rows')
