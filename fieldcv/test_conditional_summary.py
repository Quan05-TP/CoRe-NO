from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import tempfile
import sys

from . import conditional_suite as suite
from . import conditional_summary as summary


class SummaryTests(TestCase):
    def test_schedules(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys,'argv',[
                'runner','--root','a','--po-root','b','--out',str(Path(tmp)/'raw')]), \
                patch.object(suite,'run') as run:
            suite.main()
            calls = [args.args for args in run.call_args_list]
            self.assertEqual(sum(c[0]=='conditional_summary' for c in calls),4)
            self.assertEqual(sum(c[0]=='identified_run' for c in calls),6)
            self.assertEqual(sum('--anchored' in c for c in calls),3)
            self.assertEqual(sum(c[0]=='anchor_controls' for c in calls),3)

    def test_strongest_control_and_budget_separation(self):
        records, history = {}, {}
        for seed in (1,2):
            case = ('PO',0,.5,'fixed',16,seed)
            def row(loss):
                return dict(seconds=.2,rmse=loss,metadata={'geometry':dict(axis=0,upper=False)})
            history[case] = {m:row(.7) for m in summary.HISTORY}
            records[False,case] = dict(kernel=row(.6),response=row(.3),contrast=row(.7))
            records[True,case] = {m:row(.5) for m in summary.ANCHORED+summary.anchor_controls.ARMS}
            records[True,case].update(response_bounded=row(.4),adaptive_short=row(.2))
        zero, one = summary.summarize(records,history)
        self.assertAlmostEqual(zero['reselect_lo'],50.)
        self.assertAlmostEqual(one['reselect_hi'],-100.)
        self.assertEqual(one['axis0_lower_n'],2)
        self.assertAlmostEqual(one['axis0_lower_gain'],-100.)
        self.assertEqual(one['best'],'adaptive_short')
        self.assertAlmostEqual(one['matched_gain'],20.)
