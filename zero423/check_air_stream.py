"""Test staged transport batches against actual compiler outputs from local VTK."""
import argparse,json,tempfile,zipfile
from pathlib import Path
import numpy as np
import air_stream as s
import other_data as d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    a=p.parse_args()
    raw,tail,names=s.source_header(a.source,a.cache)
    names=names[:s.BATCH]
    packet=a.cache/'cases-0000.zip'
    d.require(d.digest(packet)==packet.with_suffix('.sha256').read_text().strip(),'bad staged batch')
    index={r['name']:(packet,r) for r in s.get_index(packet,names)}
    with tempfile.TemporaryDirectory(dir=a.cache.parent) as temp:
        root=Path(temp)
        with zipfile.ZipFile(s.IndexedPrefix(a.source,tail)) as z:
            for name in names:
                (root/name).mkdir()
                for ext in s.SUFFIX:
                    f=name+'/'+name+ext
                    (root/f).write_bytes(z.read('Dataset/'+f))
                    d.require(d.digest(root/f)==index[name][1]['source'][f],'source hash')
        for task in d.AIR_TASKS:
            for view in ('train','test'):
                output=root/(task+'-'+view)
                summary=s.emit(output,names,task,view,index)
                result={k.stem:np.load(k,allow_pickle=False,mmap_mode='r') for k in output.glob('*.npy')}
                for i,name in enumerate(names):
                    ref=d.air_mesh(root,name,task,view)
                    n=len(ref[1])
                    np.testing.assert_array_equal(result['x'][i],ref[0])
                    for key,a_ref in zip(('q','y','weight','core','wall'),ref[1:6]):
                        np.testing.assert_array_equal(result[key][i,:n],a_ref.astype(result[key].dtype))
                        d.require(not result[key][i,n:].any(),'padding')
                    d.require(result['mask'][i,:n].all() and not result['mask'][i,n:].any(),'mask')
                    d.require(result['group'][i]==(ref[-1] if task=='AG' else name),'group')
                    d.require(result['geometry'][i]==ref[-1] and result['case'][i]==name,'metadata')
                d.require(summary['labels']==int(result['mask'].sum()),'mask count')
                if view=='test' and task in ('AR','AG','AA'):
                    with np.load(root/'view_NoTaps.npz',allow_pickle=False) as alt:
                        np.testing.assert_array_equal(alt['x'][:,:,:7],result['x'][:,:,:7])
                        d.require(not alt['x'][:,:,7:].any(),'unexpected pressure')
                        np.testing.assert_array_equal(alt['group'],result['group'])
                del result
                print(task,view,summary['labels'],'ok',flush=True)

if __name__=='__main__':main()
