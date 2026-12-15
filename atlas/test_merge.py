"""Synthetic archives only: python -m unittest atlas.test_merge."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from . import merge


class Merge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.src, self.out = root/"stopped", root/"formal"
        for base in (self.src,self.out):
            for d in ("state","done","weights"):
                (base/d).mkdir(parents=True)
        self.inputs = {"HX":"1"*64,"LDC":"2"*64}
        self.rows = []
        def add(stage,track,name,config,dependencies=""):
            seed = "7" if stage=="tune" else "13"
            key = ".".join([stage,track,"HX",name,seed,config])
            self.rows.append(dict(id=key, stage=stage,track=track,task="HX",model=name,seed=seed,
                                  config=config,depends_on=dependencies))
            return key
        self.tune = add("tune","single","QPE","A")
        self.fit = add("fit","single","QPE","val_best", self.tune)
        self.ablate = add("fit","ablate","NoGain","parent", self.fit)
        self.exposure = add("fit","exposure","QPE","parent",self.fit)
        self.env = dict(torch="2.1",cuda="12",python="3.8.20",gpu="local")
        env_patch = patch.object(merge,"_environment",return_value=self.env)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        h = merge.digest(merge.MATRIX)
        self.stamp = dict(self.env,matrix=h,tasks=["HX","LDC"],code={
            k:v for k,v in merge._local_code().items() if k in merge.REQUIRED})
        (self.src/"HX.pin").write_text(self.inputs["HX"])
        self.lock = dict(inputs=self.inputs,manifest=h,smoke=0,ids=[r["id"] for r in self.rows])
        (self.out/"lock.json").write_text(json.dumps(self.lock))

    def record(self,key):
        weights = self.src/"weights"/(key+".pt")
        torch.save({"module":torch.ones(11)},weights)
        record = dict(key=key,val=.7,config="A",smoke=False,params=11,seconds=600.,
                      checks=2,steps=1000,best_step=500,sha256=merge.digest(weights))
        path = self.src/"done"/(key+".json")
        path.write_text(json.dumps(record))
        return path

    def ingest(self):
        (self.src/"shard.json").write_text(json.dumps(self.stamp))
        return merge.import_shards([self.src],self.out,self.rows,self.inputs,"local")

    def resume(self):
        return merge.import_shards([],self.out,self.rows,self.inputs,"local")

    def test_partial_same_runtime_and_idempotent_resume(self):
        self.record(self.tune)
        (self.src/"state"/(self.tune+".pt")).write_bytes(b"resume checkpoint")
        self.assertEqual(self.ingest(), self.resume())
        self.assertEqual(self.ingest(), self.resume())
        self.assertEqual([p.stem for p in (self.out/"done").iterdir()], [self.tune])
        self.assertFalse(list((self.out/"state").iterdir()))
        (self.out/"weights"/(self.tune+".pt")).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "changed imported file"):
            self.resume()

    def test_foreign_gpu_partial_is_a_backup_only(self):
        self.stamp["gpu"]="other"
        self.record(self.tune)
        self.record(self.fit)
        plan = self.ingest()
        self.assertEqual(plan["cross_track_unmatched"],[])
        self.assertFalse(list((self.out/"done").iterdir()))
        self.assertEqual(len(list((self.out/"unscored").rglob("*.pt"))),2)

    def test_parallel_runtime_preserved(self):
        for key in [self.tune,self.fit,self.ablate]:
            self.record(key)
        config = dict(self.stamp,lanes=6,threads=1,scheduler="e"*64)
        (self.src/"lanes.json").write_text(json.dumps(config))
        plan = self.ingest()
        self.assertEqual(plan["track_runtimes"]["HX"]["single"]["lanes"],6)
        self.assertEqual(plan["cross_track_unmatched"],["HX"])
        self.assertEqual(plan,self.resume())

    def test_whole_foreign_block_exposure_integrity(self):
        self.stamp["gpu"]="other"
        for row in self.rows:
            self.record(row["id"])
        for k in (500,1000):
            torch.save({"module":torch.full((11,),float(k))},
                       self.src/"state"/f"{self.exposure}.{k}.pt")
        plan = self.ingest()
        self.assertEqual(plan["cross_track_unmatched"],["HX"])
        self.assertEqual(len(list((self.out/"done").iterdir())),4)
        milestone = self.out/"state"/f"{self.exposure}.500.pt"
        self.assertTrue(milestone.exists())
        milestone.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "changed imported file"):
            self.resume()

    def test_malformed_or_missing_exposure(self):
        for row in self.rows:
            self.record(row["id"])
        (self.src/"state"/f"{self.exposure}.500.pt").write_bytes(b"incomplete")
        self.ingest()
        self.assertEqual(len(list((self.out/"done").iterdir())),3)
        self.assertFalse((self.out/"done"/(self.exposure+".json")).exists())

    def test_reject_missing_code_pin_wrong_config_and_foreign_key(self):
        self.record(self.tune)
        state = self.record(self.fit)
        removed = self.stamp["code"].pop("zero423/baselines.py")
        with self.assertRaisesRegex(ValueError,"missing code"):
            self.ingest()
        self.stamp["code"]["zero423/baselines.py"]=removed
        (self.src/"HX.pin").write_text("7"*64)
        with self.assertRaisesRegex(ValueError,"changed data"):
            self.ingest()
        (self.src/"HX.pin").write_text(self.inputs["HX"])
        state.write_text(json.dumps(dict(json.loads(state.read_text()),config="B")))
        with self.assertRaisesRegex(ValueError,"wrong config"):
            self.ingest()
        self.record(self.fit)
        (self.src/"done"/"unknown.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"foreign receipt"):
            self.ingest()
        self.assertFalse(list((self.out/"done").iterdir()))

    def test_symlink_and_existing_file_not_clobbered(self):
        self.record(self.tune)
        source = self.src/"weights"/(self.tune+".pt")
        dest = self.out/"weights"/source.name
        dest.write_bytes(b"local")
        with self.assertRaisesRegex(ValueError,"changed imported"):
            self.ingest()
        self.assertEqual(dest.read_bytes(),b"local")
        dest.unlink()
        try:
            dest.symlink_to(source)
        except OSError:  # Windows without symlink permission
            return
        with self.assertRaisesRegex(ValueError,"refusing link"):
            self.ingest()
