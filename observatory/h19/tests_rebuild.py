import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from ..h15 import pack
from . import rebuild,repack

class Reproduction(unittest.TestCase):
    def test_rebuild_matches_historical_repack(self):
        with TemporaryDirectory() as d:
            target=Path(d)/"out"
            for src,grid in [("widewave","wide"),("transport","multi")]:
                root=Path(d)/("fresh_"+src)
                (root/src).mkdir(parents=True)
                n=1+max(max(pack.on_grid(pack.layout(k),grid))
                        for k in ("Twelve","Thermal1Now","FourHybrid"))
                with patch.dict(pack.SETTINGS,{src:(4,2,grid)}):
                    for i in range(4):
                        for j in range(8):
                            v=(i*8+j)
                            x=np.arange(2*n,dtype=np.float32).reshape(2,n)+v/100.
                            np.savez(root/src/f"s{j:02d}.{i:04d}.npz",x=x,
                                seed=v,velocity=-x,y=x[:,:16])
                    pack.build(root,src,(*rebuild.PLANS,"FourHybrid"))
                    pack.verify(root,src,rebuild.PLANS)
                    a=rebuild.inspect(root,src)
                    self.assertEqual(a["counts"],dict(fit=16,dev=16,cal=16,design=16))
                    prior={**a,"digests":dict(a["digests"])}
                    prior["digests"]["FourHybrid"]=pack.get_digest(root/"panels"/src/"FourHybrid.npy")
                    rebuild.write(root/"supply.json",{src:prior})
                    alt=repack.extract(target,root,root,src)
                    for key in a:self.assertEqual(a[key],alt[key])
                    with self.assertRaises(FileExistsError):rebuild.assert_open(root)
                    fp=root/"panels"/src/"Twelve.npy"
                    x=np.load(fp,mmap_mode="r+")
                    x[1,0]+=1
                    x.flush()
                    del x
                    with self.assertRaises(ValueError):rebuild.inspect(root,src)
