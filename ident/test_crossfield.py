"""Frame arithmetic, observation isolation, and replay on synthetic data."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import audit, crossfield as c, panels


class Crossfield(unittest.TestCase):
    def test_offsets_and_target_crop(self):
        for task, h, w, channels, times in [
                ("RBv",512,128,2,200), ("FlowNext",128,128,1,21), ("WaveNext",256,256,1,102)]:
            _,frame,_,component = c.TASKS[task]
            shape = [5,times,h,w]+([2] if channels==2 else [])
            info = dict(shape=shape,bytes=int(np.prod(shape))*4+512,url="synthetic",offset=512)
            meta = dict(target_frame=frame,component=component,files={"obj":info})
            field = np.arange(h*w,dtype="f4").reshape(h,w)
            v = field[h//4:3*h//4].copy()
            v[:,:w//4] = np.nan
            v[:,3*w//4:] = np.nan
            if component is not None:
                v = np.stack((np.full_like(v,np.nan),v),axis=-1)
            offset = 512+(3*times+frame)*h*w*channels*4+v.nbytes//2
            with patch.object(c.grid,"_range",return_value=v.tobytes()) as call:
                center,_ = c._target(meta,"obj-003",Path("."))
            call.assert_called_once_with("synthetic",offset,v.nbytes,info["bytes"],Path("obj-003.bin"))
            np.testing.assert_array_equal(center,panels.coarsen(field[None])[0,panels.CORE])

    def test_end_to_end_reuse_split_order_and_resume(self):
        rng = np.random.default_rng(83)
        with TemporaryDirectory() as d:
            src = Path(d)
            out = src/"views"
            info = dict(task="CFD",source=dict(url=c.grid.CFD,bytes=c.grid.SIZE,offset=13762562048,
                                               frame=10,field="pressure",layout=[10000,21,128,128]),
                        splits={})
            jobs = {}
            originals = {}
            for i,split in enumerate(panels.SPLITS):
                ids = [3*i+1,3*i+2,3*i]
                groups = np.asarray([f"CFD-{j:05d}" for j in ids])
                old = rng.normal(size=(3,128,128)).astype("f4")
                old[:,32:96,32:96] = np.nan
                new = 100*rng.normal(size=old.shape).astype("f4")
                originals[split] = (groups,old,panels.coarsen(new)[:,panels.CORE])
                for j,k in enumerate(ids):
                    jobs[13762562048+(k*21+13)*65536+16384] = new[j,32:96].tobytes()
                path = src/f"CFD.{split}.npz"
                np.savez(path,group=groups,field=old)
                info["splits"][split] = dict(count=3,sha256=panels.digest(path),
                                            ranges_sha256=dict.fromkeys(groups,"fixture"))
            (src/"CFD.source.json").write_text(json.dumps(info))
            with patch.object(c.grid,"_range",side_effect=lambda url,offset,*rest:jobs[offset]),redirect_stdout(StringIO()):
                for _ in range(2):
                    c.compile_task(src,out,"FlowNext",2)
            g,old,y = originals["test"]
            labels = panels.read(out/"labels"/"FlowNext.npz")
            np.testing.assert_array_equal(labels["group"],g)
            np.testing.assert_array_equal(labels["y"],y.astype("f4"))
            for layout in ("dense","sparse"):
                audit._panel(out/layout,"FlowNext")
                batch = panels.read(out/layout/"FlowNext.test.npz")
                self.assertEqual(set(batch),{"x","group"})
                np.testing.assert_array_equal(batch["group"],g)
                mask = panels.sensor(layout)
                train = c._exterior(originals["train"][1])[:,mask]
                expected = (c._exterior(old)[:,mask]-train.mean(0))/train.var(0).mean()**.5
                np.testing.assert_allclose(batch["x"][:,0,mask],expected,rtol=2.e-6)
                self.assertFalse(batch["x"][:,:,~mask].any())
            with self.assertRaisesRegex(ValueError,"inconsistent"):
                c._save_checked(out/"dense"/"FlowNext.test.npz",x=np.zeros(1))


if __name__=="__main__":
    unittest.main()
