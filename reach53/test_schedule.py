import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import itertools
import torch
from .schedule import (SEARCH,RATES,TUNESEEDS,search_schedule,fit_schedule,SEEDS,
                       make_shard,read_shard,bank,primary_rows,validate_record,source_mix)
from .budget import configure


class Schedule(unittest.TestCase):
    def test_tasks(self):
        g=search_schedule(SEARCH)
        search=[tuple(q)for d in g for q in d]
        self.assertEqual(len(search),len(SEARCH)*len(RATES)*len(TUNESEEDS))
        self.assertEqual(set(search),set(itertools.product(SEARCH,TUNESEEDS,RATES)))
        self.assertEqual(len(SEARCH),len(set(SEARCH)))
        for i in range(8):
            chosen={m:{"lr":RATES[1]}for m in SEARCH}
            q=fit_schedule(chosen,i)
            self.assertEqual(set(x[0]for x in q),set(SEARCH))
            self.assertTrue(all(j[1]==SEEDS[i]for j in q))
        self.assertFalse(set(SEEDS).intersection(TUNESEEDS))

    def test_sharing(self):
        configure()
        with TemporaryDirectory()as folder:
            root=Path(folder)
            path=make_shard(root,3,0,"cpu",1,2)
            check=read_shard(path)
            independently=source_mix(3,0,"cpu",1,2)
            self.assertTrue(torch.equal(check,independently))
            x=bank(root,3,devices=1,device="cpu",blocks=1,count=2)
            self.assertTrue(torch.equal(check,x))
            with path.with_suffix(".pt").open("ab")as f:f.write(b"!!")
            with self.assertRaises(ValueError):read_shard(path)


if __name__=="__main__":unittest.main()
