"""Run with python -m unittest atlas.test_report."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from .report import aggregate, generate, holm, paired, PUBLIC


class TestReport(unittest.TestCase):
    def test_null_floor_checked_on_pair_not_individual_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"scores.csv"
            first = ("task,group,entity,layer,view,context,rmse,mse,null_floor_mse\n"
                     "Darcy,A,left,null,main,0,0,0,1\n")
            path.write_text(first+"Darcy,A,right,null,main,0,2,4,1\n")
            self.assertEqual(next(aggregate(path))[1]["mse"],2.)
            path.write_text(first+"Darcy,A,right,null,main,0,1,1,1\n")
            with self.assertRaisesRegex(ValueError,"theoretical lower bound"):
                list(aggregate(path))

    def test_groups(self):
        # The extra observation of lake X must not upweight it within its cell;
        # the cell with two lakes must not have double the weight of another.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'scores.csv'
            path.write_text('task,group,entity,layer,view,context,rmse\n'
                            'Lake,A,X,main,main,0,1\nLake,A,X,main,main,0,3\n'
                            'Lake,A,Y,main,main,0,4\nLake,B,Z,main,main,0,7\n')
            _,s,_,v = next(aggregate(path))
            self.assertEqual(s['rmse'],5.)
            self.assertEqual(v.tolist(),[3.,7.])

    def test_paired(self):
        error = np.arange(1,16,dtype=float).reshape(5,3)
        first,second = paired([error,error*2,error],reps=500)
        self.assertAlmostEqual(first['gain'],.5)
        self.assertAlmostEqual(first['lo95'],.5)
        self.assertEqual(second['p'],1.)
        np.testing.assert_allclose(holm([.06,.01,.04]),[.08,.03,.08])

    def test_validation_champion_separate_from_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'done').mkdir()
            (path/'scores').mkdir()
            matrix = []
            for task in PUBLIC:
                for model,score,val in [('QPE',1,1),('A',1.2,.5),('B',.9,1.)]:
                    for seed in (13,29):
                        name = f'{task}-{model}-{seed}'
                        matrix.append(dict(task=task,id=name,model=model,seed=seed,
                                           track='single',stage='fit'))
                        (path/'done'/(name+'.json')).write_text(json.dumps(dict(val=val)))
                        (path/'scores'/(name+'.csv')).write_text(
                            'task,group,entity,layer,view,context,rmse,seconds\n'+
                            ''.join(f'{task},{g},{g},main,{view},0,{score:g},.001\n'
                                    for g in 'ab' for view in ['main','active4','active8']))
            manifest = path/'m.csv'
            pd.DataFrame(matrix).to_csv(manifest,index=False)
            generate(path,manifest,reps=300,figures=False)
            table = pd.read_csv(path/'report'/'comparisons.csv')
            self.assertEqual(set(table[table.val_winner].rival),{'A'})
            self.assertEqual(set(table[table.test_oracle].rival),{'B'})
            self.assertEqual(len(table.holm.dropna()),6)
            self.assertIn('not established',(path/'report'/'summary.md').read_text(encoding='utf8'))
            (path/'scores'/'AR-QPE-13.csv').unlink()
            with self.assertRaisesRegex(ValueError,'coverage'):
                generate(path,manifest,reps=300,figures=False)


if __name__ == '__main__':
    unittest.main()
