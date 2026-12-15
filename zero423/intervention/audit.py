"""Audit the frozen matched-work comparison and reconstruct all tables."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from universal.stats import check, digest, decode, member, contrast, paired_draws, holm

SEEDS=(13,29,47)
AIR=('AR','AA','AG')
LINEAR=('RP','RW')
N=dict(AR=496,AA=196,AG=511,LDC=988,HX=310,LK=67,CH=32,RP=256,RW=256)
HIST=dict(AR='Pressure+GF',AA='Pressure+GF',AG='Pressure+GF',LDC='Geometry',HX='IDWRidge',LK='MIMO')
DRAWS=10000
RNG=20261215


def validate_fit(frozen):
    receipts=frozen['models']
    check(set(receipts)=={f'{t}-{s}' for t in N for s in SEEDS}, 'incomplete block list')
    rows=[]
    for name,r in receipts.items():
        t,seed=name.split('-')
        a,b=(r['arms'][m] for m in ('Direct','Paired'))
        check(a['parameters']==b['parameters']>0 and a['steps']==b['steps'],'different budgets')
        if t in LINEAR:
            check(a['steps']==1 and r['info']['probes']==64,'modal budget')
        else:
            check(r['identical_initial_state'] and r['shared_batch'] and a['steps']==5000
                  and r['labels_per_arm']>0,'different minibatches or weights')
            for rec in (a,b):
                check([h['step'] for h in rec['history']]==list(range(500,5001,500)), 'validation count')
        check(all(v['seconds']>0 and len(v['sha256'])==64 for v in (a,b)),'missing timer or checkpoint')
        rows.append(dict(task=t,seed=seed,device=r['device'],parameters_per_arm=a['parameters'],
                         steps_per_arm=a['steps'],labels_per_arm=r.get('labels_per_arm',1024*64),
                         direct_s=a['seconds'],paired_s=b['seconds'],time_ratio=b['seconds']/a['seconds'],
                         direct_sha256=a['sha256'],paired_sha256=b['sha256']))
    check({r['device'] for r in rows}==set(range(4)), 'missing worker')
    return rows


def arrays(task,v,blocks,families):
    models=list(blocks[0])
    keys=sorted(blocks[0]['Direct']['mse_by_group'])
    check(len(keys)==(N[task]//2 if v in ('signal','difference') else N[task]), 'case count')
    check(all(sorted(b)==sorted(models) for b in blocks), 'missing seed')
    expected={'Direct','Paired'}
    if task=='CH':
        expected.update(('Guarded','CF','NP','PhysicsOnly'))
        check(keys==sorted(families), 'CH IDs')
    if task in HIST:
        expected.add(HIST[task])
    check(set(models)==expected, 'missing comparator')
    out={}
    for m in models:
        rows=[b[m] for b in blocks]
        check(all(sorted(r['mse_by_group'])==keys and r['groups']==len(keys) for r in rows), 'unpaired')
        x=np.array([[r['mse_by_group'][k] for k in keys] for r in rows])
        check(np.isfinite(x).all() and (x>=0).all() and x.ndim==3,'invalid score')
        np.testing.assert_allclose(np.sqrt(x.mean((1,2))),[r['error'] for r in rows],rtol=4.e-6,atol=1.e-15)
        out.setdefault('field',{})[m]=x.mean(-1)
        if task in AIR:
            out.setdefault('viscosity',{})[m]=x[:,:,3]
            out.setdefault('pressure_velocity',{})[m]=x[:,:,:3].mean(2)
        if task=='CH' and v!='center':
            therm=[r['thermal'] for r in rows]
            check(all(list(h['signal_by_family'])==families for h in therm),'CH family order')
            idx=[families.index(k) for k in keys]
            d=np.array([h['paired_error_mse_by_family'] for h in therm])[:,idx]
            zero=np.array([[h['signal_by_family'][k] for k in keys] for h in therm])
            np.testing.assert_allclose(np.sqrt(d.mean(1)),[h['paired_response_error_rms'] for h in therm])
            np.testing.assert_allclose(np.sqrt(zero.mean(1)),[h['paired_field_signal_rms'] for h in therm])
            res=out.setdefault('response',{})
            if 'Zero' in res:
                np.testing.assert_array_equal(res['Zero'],zero)
            res.update({m:d,'Zero':zero})
    for x in out.pop('pressure_velocity',{}).values():
        np.testing.assert_allclose(x,out['field']['Direct']*4/3-out['viscosity']['Direct']/3,rtol=1.e-6)
    return keys,out


def compare(task,v,keys,metric,methods):
    table=[]
    parts={'all':np.ones(len(keys),bool)}
    if task=='CH':
        for name in ('id','ood'):
            parts[name]=np.array([k.startswith('test-'+name+'-') for k in keys])
            check(parts[name].sum()==16,'CH stratum')
    for sub,mask in parts.items():
        means=np.stack([a.mean(0) for a in methods.values()],1)
        if task=='CH' and sub=='all':
            draws=.5*(paired_draws(means[parts['id']],DRAWS,RNG)+paired_draws(means[parts['ood']],DRAWS,RNG+1))
        else:
            draws=paired_draws(means[mask],DRAWS,RNG)
        boot=dict(zip(methods,draws.T))
        for ref in methods:
            if ref=='Paired':
                continue
            family='diagnostic'
            if ref=='Direct' and v=='test' and sub=='all':
                if task=='CH':
                    family='primary'
                elif task in HIST and metric=='field':
                    family='retrospective'
            row=contrast(methods['Paired'][:,mask],methods[ref][:,mask],boot['Paired'],boot[ref])
            table.append(dict(task=task,view=v,metric=metric,subset=sub,reference=ref,family=family,**row))
    return table


def export(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def partition_error(field_rms, difference_rms):
    """Physical units. Pair averages and half-differences are orthogonal."""
    change_mse=(difference_rms/2.)**2
    total=field_rms**2
    check(total>0 and change_mse<=total*(1.+1.e-6), 'incompatible response units')
    mean_rms=np.sqrt(max(0.,total-change_mse))
    return dict(field_rms=field_rms, difference_rms=difference_rms, pair_mean_rms=mean_rms,
                difference_share_pct=100.*change_mse/total,
                best_field_gain_if_only_fixing_difference_pct=100.*(1.-mean_rms/field_rms))


def detail(task,items):
    rows=[]
    for name in items[0]['test']:
        recs=[i['test'][name] for i in items]
        mse=np.stack([list(r['mse_by_group'].values()) for r in recs]).mean((0,1))
        for i,v in enumerate(mse):
            rows.append(dict(task=task,model=name,channel=i+1,rmse=np.sqrt(v),
                             share_pct=100*v/mse.sum() if mse.sum() else None))
    return rows


def analyze(path,sha256,out,original=None,deployment=None):
    check(digest(path.read_bytes())==sha256,'result digest')
    historical=None
    if original:
        from universal.stats import ORIGINAL
        check(digest(original.read_bytes())==ORIGINAL,'history digest')
        with ZipFile(original) as z:
            historical=decode(member(z,'score_receipts.json'))
    rows,channels,thermal,stability=[],[],[],[]
    summary_weather={}
    with ZipFile(path) as z:
        def get(k):
            return decode(member(z,k+'.json'))
        design,frozen,state,meta=[get(k) for k in ('design','freeze','state','provenance')]
        check(frozen['design']==digest(member(z,'design.json')),'freeze mismatch')
        if deployment:
            with ZipFile(deployment) as src:
                for key,val in design['source'].items():
                    check(digest(member(src,key))==val,'source mismatch '+key)
        check(state['phase']=='complete' and state['done']==27 and len(design['devices'])==4,'incomplete')
        check(set(design['tasks'])==set(N) and tuple(design['seeds'])==SEEDS,'wrong split')
        families=[f'test-{label}-blind-{offset+i}' for label,offset in [('id',9815000),('ood',9825000)] for i in range(16)]
        check(families==design['families']==list(meta['family_records']),'not fresh set 3')
        check(meta['max_heat_residual']<1.e-10,'simulation quality')
        budgets=validate_fit(frozen)
        for t in N:
            items=[get(f'score-{t}-{seed}') for seed in SEEDS]
            expected={'test'}
            if t=='CH':
                expected.update(('center','test_pre','test_2x','test_4x'))
            if t in LINEAR:
                expected.update(('signal','difference'))
            check(all(set(item)==expected for item in items),'missing views')
            if t in AIR and historical:
                for seed,item in zip(SEEDS,items):
                    check(item['test']['Pressure+GF']['historical_sha256']==historical[f'{t}-GF-{seed}']['score_sha256'],'GF origin')
            for v in sorted(expected):
                blocks=[item[v] for item in items]
                keys,metrics=arrays(t,v,blocks,families)
                if v=='test':
                    channels.extend(detail(t,items))
                if t=='CH' and v!='center':
                    for method in blocks[0]:
                        field=np.mean([item[method]['physical_rmse'][0]**2 for item in blocks])**.5
                        change=np.sqrt(metrics['response'][method].mean())
                        thermal.append(dict(view=v,model=method,**partition_error(field,change)))
                if t=='LK':
                    for method in blocks[0]:
                        weather=[item[method]['weather_cell_balanced'] for item in blocks]
                        check(all(w['cells']==58 for w in weather),'weather cells')
                        summary_weather[method]=np.mean([w['error']**2 for w in weather])**.5
                if v=='signal':
                    continue
                if v=='difference':
                    sk,sv=arrays(t,'signal',[it['signal'] for it in items],families)
                    check(sk==keys,'difference alignment')
                    metrics={'input_difference':dict(metrics['field'],Zero=sv['field']['Direct'])}
                for m,methods in metrics.items():
                    rows.extend(compare(t,v,keys,m,methods))
                    if v=='test' and m in ('field','response'):
                        for i,s in enumerate(SEEDS):
                            a,b=[np.delete(methods[k],i,axis=0).mean() for k in ('Paired','Direct')]
                            stability.append(dict(task=t,metric=m,omitted_seed=s,
                                                  remaining_gain_pct=100.*(1.-np.sqrt(a/b))))
        summary=dict(state=state,devices=design['devices'],result_sha256=sha256,
                     freeze_sha256=digest(member(z,'freeze.json')),design_sha256=frozen['design'],
                     source=design['source'],max_heat_residual=meta['max_heat_residual'],
                     split_audit={t:frozen['models'][t+'-13']['info'] for t in N},
                     full_historical_gf_check=historical is not None,draws=DRAWS,seed=RNG,
                     deployment_sha256=digest(deployment.read_bytes()) if deployment else None,
                     weather_balanced_rmse=summary_weather,
                     comparisons=len(rows),scope='Fixed fits, group-paired percentile bootstrap. Two primary and six retrospective tests corrected separately. All other comparisons exploratory.')
    for family,n in [('primary',2),('retrospective',6)]:
        subset=[r for r in rows if r['family']==family]
        check(len(subset)==n,'missing tests')
        holm(subset,n)
    out.mkdir(parents=True,exist_ok=True)
    export(out/'budget.csv',budgets)
    export(out/'thermal.csv',thermal)
    export(out/'channels.csv',channels)
    export(out/'stability.csv',stability)
    export(out/'comparisons.csv',rows)
    export(out/'key.csv',[r for r in rows if r['subset']=='all' and r['view']=='test' and r['metric']!='viscosity'])
    (out/'audit.json').write_text(json.dumps(summary,allow_nan=False,indent=2),encoding='utf8')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--original',type=Path)
    parser.add_argument('--deployment',type=Path)
    rows=analyze(**vars(parser.parse_args()))
    for r in rows:
        if r['family']!='diagnostic':
            print(r['task'],r['metric'],r['reference'],r['gain_pct'],r['gain_lo'],r['gain_hi'],r['p_holm'])
