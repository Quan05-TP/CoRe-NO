"""Generated toy scores and receipts only. No trajectory data or checkpoints."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

from recovery import group_audit as ga


def frame(task,view='main',scale=1.,context='0'):
    rows = []
    groups = ga.GROUPS[task] if view=='main' else 32
    twins = 2 if task in ga.TWIN else 1
    windows = 16 if task=='CY' and view=='main' else 1
    n = {'HX':627,'LDC':841}.get(task,300) if view=='main' else 256
    for i in range(groups):
        for world in range(twins):
            for k in range(windows):
                error = (i+1.+world*.5+k*.1)*scale
                fields = dict.fromkeys(ga.METRICS,error)
                rows.append(dict(task=task,layer='main',view=view,context=context,
                                 group=f'{i:04d}',entity=f'{i:04d}-{world}',points=n,
                                 sites=ga.sites(task,view),policy='' if view in ga.RANKS else 'uniform',
                                 field_drift=.07,**fields))
    return pd.DataFrame(rows)


def simulated_panel():
    records,controls = {},{}
    rng = np.random.default_rng(711)
    for task in ga.TASKS:
        controls['single',task] = 'FNO'
        if task in ga.PUBLIC:
            controls['heldout',task] = 'GINO'
        def insert(track,method,s,base,scale,context='0',view='main'):
            vals = {k:base*scale for k in ga.METRICS}
            vals['field_drift'] = np.zeros_like(base)+.01
            records[track,task,method,s,context,view] = vals
        for s in ga.SEEDS:
            base = rng.uniform(.5,1.2,size=9)
            insert('single','QPE',s,base,1.)
            insert('single','FNO',s,base,2.)
            if task in ga.ABLATIONS:
                insert('ablate','NoCompression',s,base,.5)
            for view in ga.RANKS:
                insert('single','QPE',s,base,12/int(view[4:]),view=view)
            if task in ga.SENSORS:
                for view in ga.VIEWS:
                    insert('single','QPE',s,base,.5 if view=='uniform16' else 1.,view=view)
                    insert('single','FNO',s,base,2.,view=view)
            if task in ga.PUBLIC:
                for c,f in [('0',1.),('16',.75),('64',.5)]:
                    insert('heldout','QPE',s,base,f,context=c)
                    insert('heldout','GINO',s,base,2.,context=c)
    return records,controls


class GroupAudit(TestCase):
    def test_trajectory_and_twin_weighting(self):
        for t in ('CY','Darcy','Transport'):
            df = frame(t)
            vectors,info = ga.cluster(df,t,'main')
            self.assertEqual(info['groups'],ga.GROUPS[t])
            self.assertEqual(info['cases'],1600 if t=='CY' else 512)
            self.assertAlmostEqual(vectors['rmse'][0],1.75 if t=='CY' else 1.25)
            with TemporaryDirectory() as d:
                path = Path(d)/'mock.csv'
                df.to_csv(path,index=False)
                _,summary,_,official = next(ga.report.aggregate(path))
                np.testing.assert_allclose(vectors['rmse'],official)
                self.assertEqual(info['groups'],summary['groups'])
            with self.assertRaises(ValueError):
                ga.cluster(df.iloc[1:],t,'main')
            shuffled = df.sample(frac=1,random_state=13)
            self.assertEqual(ga.cluster(shuffled,t,'main')[1],info)

    def test_lake_hierarchy_and_layout(self):
        source = frame('Lake')
        repeated = pd.concat([source,source.loc[[0]*690]],ignore_index=True)
        repeated.loc[58:66,'entity'] = [f'new{i}' for i in range(9)]
        repeated.loc[58:66,'rmse'] = 10.
        vec,counts = ga.cluster(repeated,'Lake','main')
        self.assertEqual(counts['entities'],67)
        self.assertAlmostEqual(vec['rmse'][0],9.1)
        self.assertEqual(ga.sites('CY','uniform4'),'0|4|8|12')
        self.assertEqual(ga.sites('AR','uniform4'),'0|8|16|24')
        self.assertEqual(ga.sites('Darcy','half_outage'),'16|18|20|22|24|26|28|30')
        df = frame('CY','uniform4')
        df.loc[0,'sites']='1|4|8|12'
        with self.assertRaisesRegex(ValueError,'unequal observed sites'):
            ga.cluster(df,'CY','uniform4')
        df = frame('LDC','rank20')
        df.loc[7,'points'] = 841
        with self.assertRaisesRegex(ValueError,'quadrature'):
            ga.cluster(df,'LDC','rank20')
        with self.assertRaisesRegex(ValueError,'invalid errors'):
            ga.cluster(frame('HX').assign(channel3=np.nan),'HX','main')

    def test_read_only_selected_layout_hash_and_receipt(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            scores = root/'scores'
            scores.mkdir()
            path = scores/'abc.csv'
            main = frame('HX')
            ranks = [frame('HX',rank) for rank in ga.RANKS]
            pd.concat([main,*ranks]).to_csv(path,index=False)
            sel = {('single','HX','QPE'):{13:'abc'}}
            pins = {'abc':ga.run.digest(path)}
            records,coverage = ga.load(root,sel,pins)
            self.assertEqual(len(records),6)
            self.assertEqual(coverage['HX','full']['groups'],310)
            self.assertEqual(coverage['HX','subset']['groups'],32)
            ranks[0].loc[0,'entity'] = 'changed'
            pd.concat([main,*ranks]).to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'changed score'):
                ga.load(root,sel,pins)
            with self.assertRaisesRegex(ValueError,'unpaired population'):
                ga.load(root,sel,{'abc':ga.run.digest(path)})

    def test_champion_uses_validation_before_scores(self):
        rows,frozen = [],{}
        for arm in ('FNO','QPE','GINO'):
            for s in ga.SEEDS:
                k = f'{arm}.{s}'
                rows.append(dict(seed=str(s),model=arm,id=k,task='HX',track='single',stage='fit'))
                frozen[k] = dict(val=.3 if arm=='GINO' else .5)
        sel,champ = ga.select(rows,frozen)
        self.assertEqual(champ['single','HX'],'GINO')
        self.assertNotIn(('single','HX','FNO'),sel)
        with self.assertRaisesRegex(ValueError,'five-seed'):
            ga.select(rows[:-1],frozen)

    def test_full_derived_panel_and_holm(self):
        tables,families = ga.analyze(*simulated_panel(),reps=180)
        self.assertEqual(families,dict(main=6,no_compression=10,channels=23,rank=40,
                                       sensor=28,sensor_change=24,context=36,context_change=18))
        self.assertTrue(all(r['task']!='LDC' for r in tables['no_compression']))
        for r in tables['main']:
            self.assertAlmostEqual(r['gain'],.5)
            self.assertEqual(r['holm'] is not None,r['task'] in ga.PUBLIC)
        for r in tables['context_change']:
            self.assertGreater(r['lo95'],0)
            self.assertEqual(r['right_reduction'],0.)
        for r in tables['sensor_change']:
            if r['kind']=='uniform16->half_outage':
                self.assertLess(r['hi95'],0)
                self.assertEqual(r['left_worse_groups'],9)
        for r in tables['rank']:
            if r['left']=='rank20':
                self.assertAlmostEqual(r['gain'],.4)
        self.assertEqual({r['task'] for r in tables['rank'] if r['left']=='adaptive'},set(ga.SENSORS))
        self.assertIn('LDC',ga.overview(tables))

    def test_official_crosscheck_and_rejection(self):
        tables,_ = ga.analyze(*simulated_panel(),reps=128)
        refs = [dict(track='single',task=r['task'],layer='main',context='0',view='main',
                     val_winner='True',groups=str(r['groups']),seeds='5',qpe=str(r['left_mean']),
                     rival_rmse=str(r['right_mean']),gain=str(r['gain']),rival=r['right'],
                     p=r['p'],lo95=r['lo95'],hi95=r['hi95'],holm=r['holm']) for r in tables['main']]
        ga.crosscheck(tables['main'],refs,10000)
        refs[0]['p'] = .999
        with self.assertRaisesRegex(ValueError,'comparison mismatch'):
            ga.crosscheck(tables['main'],refs,10000)
        ga.crosscheck(tables['main'],refs,128)

    def test_archive_gate_and_atomic_publication(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            archive = root/'mock.zip'
            complete = root/'complete.json'
            raw = b'{}'
            info = dict(lock_sha256=ga.digest(raw),freeze_sha256=ga.digest(raw),manifest='a'*64)
            (root/'audit.json').write_bytes(ga.encoded(info))
            with zipfile.ZipFile(archive,'w') as z:
                z.write(root/'audit.json','review/audit.json')
                z.writestr('run_gg/freeze.json',raw)
                z.writestr('run_gg/lock.json',raw)
                z.writestr('run_gg/report/issues.txt','')
                z.writestr('run_gg/report/comparisons.csv','task\nHX\n')
            rec = dict(fits=1321,scores=925,bytes=archive.stat().st_size,review=str(root),
                       archive=str(archive),freeze=ga.digest(raw),sha256=ga.run.digest(archive))
            complete.write_bytes(ga.encoded(rec))
            with patch.object(ga.review,'verify',return_value=(info,{})):
                self.assertEqual(ga.formal(root,complete,[])[2][0]['task'],'HX')
                complete.write_bytes(ga.encoded(dict(rec,freeze='x')))
                with self.assertRaisesRegex(ValueError,'stale'):
                    ga.formal(root,complete,[])
            data,champ = simulated_panel()
            chosen = {('ablate',t,'NoCompression'):{13:'A'} for t in ga.ABLATIONS}
            dest = root/'report'
            cov = {('HX','subset'):dict(groups=32)}
            with patch.object(ga.run,'manifest',return_value=[]), \
                 patch.object(ga,'formal',return_value=({},dict(A='h'),[],{})), \
                 patch.object(ga,'select',return_value=(chosen,champ)), \
                 patch.object(ga,'load',return_value=(data,cov)),patch.object(ga,'crosscheck'):
                ga.generate(root,dest,complete,reps=125)
                with self.assertRaisesRegex(ValueError,'fresh destination'):
                    ga.generate(root,dest,complete,reps=125)
            record = json.loads((dest/'audit.json').read_bytes())
            self.assertEqual(record['holm_families']['main'],6)
            for name,pin in record['output_sha256'].items():
                self.assertEqual(ga.run.digest(dest/name),pin)
