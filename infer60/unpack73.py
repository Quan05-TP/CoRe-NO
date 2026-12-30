"""Stream RAR5 temperature arrays from the official package to whitelisted paths.

Takes an absolute path to a trusted, distribution-verified libarchive library.
Does not run scripts. Never uses archive paths for extraction.
"""
import ctypes as C,os,re,sys
from pathlib import Path
from .fetch73 import ROOT,FILES,digest
from .registry import ar

FOLDER="foil73a"
BOUND=14*1024**3
TOTAL=150*1024**3


class Reader:
    def __init__(self,lib):
        link=C.CDLL(str(lib))
        ptr=C.c_void_p
        def bind(name,restype,*args):
            fun=getattr(link,"archive_"+name)
            fun.argtypes=list(args)
            fun.restype=restype
            return fun
        self.uid=bind("read_new",ptr)()
        assert self.uid
        self.open=bind("read_open_filename",C.c_int,ptr,C.c_char_p,C.c_size_t)
        self.next=bind("read_next_header",C.c_int,ptr,C.POINTER(ptr))
        self.skip=bind("read_data_skip",C.c_int,ptr)
        self.data=bind("read_data",C.c_ssize_t,ptr,ptr,C.c_size_t)
        self.name=bind("entry_pathname",C.c_char_p,ptr)
        self.size=bind("entry_size",C.c_longlong,ptr)
        self.kind=bind("entry_filetype",C.c_uint,ptr)
        self.free=bind("read_free",C.c_int,ptr)
        self.error=bind("error_string",C.c_char_p,ptr)
        self.require(bind("read_support_format_rar5",C.c_int,ptr)(self.uid))

    def require(self,n):
        if n<0:raise RuntimeError(self.error(self.uid))

    def parts(self,f):
        self.require(self.open(self.uid,os.fsencode(f),1024*1024))
        item=C.c_void_p()
        while True:
            ok=self.next(self.uid,C.byref(item))
            self.require(ok)
            if ok==1:break
            assert ok==0
            name=self.name(item).decode("utf8")
            name=name.replace(chr(92),"/").split("/")[-1]
            if not re.fullmatch(r"Thot_\d\d_\d\d[.]mat",name):
                self.require(self.skip(self.uid))
                continue
            assert self.kind(item)==0o100000
            size=self.size(item)
            assert 0<size<BOUND
            yield name,size

    def output(self,dest,n):
        if dest.exists():
            assert dest.stat().st_size==n
            self.require(self.skip(self.uid))
            return
        tmp=dest.with_suffix(".partial_"+str(os.getpid()))
        buf=C.create_string_buffer(8*1024**2)
        with tmp.open("xb")as fp:
            while fp.tell()<n:
                got=self.data(self.uid,buf,min(len(buf),n-fp.tell()))
                self.require(got)
                assert got>0
                fp.write(memoryview(buf)[:got])
            last=self.data(self.uid,buf,1)
            self.require(last)
            assert last==0 and fp.tell()==n
        os.link(tmp,dest)
        tmp.unlink()


def convert(home,which,lib):
    assert which in ("10um","5um")
    name=which+"-DATA.rar"
    source=home/ROOT/name
    proof=ar.get(source.with_name(name+".json"))
    assert proof["md5"]==FILES[name][2]and proof["size"]==FILES[name][1]
    assert proof["sha256"]==digest(source)
    root=home/FOLDER/which
    root.mkdir(exist_ok=True,parents=True)
    r=Reader(lib)
    info={}
    total=0
    try:
        for file,size in r.parts(source):
            assert file not in info
            total+=size
            assert total<=TOTAL
            dest=root/file
            print("begin",file,size,flush=True)
            r.output(dest,size)
            import h5py
            if h5py.is_hdf5(dest):
                with h5py.File(dest,"r")as f:
                    obj=f.get("Im_therm",getlink=True)
                    assert isinstance(obj,h5py.HardLink)
                    mat=f["Im_therm"]
                    assert not mat.external and not mat.is_virtual
                    shape=mat.shape[::-1]
                    kind=str(mat.dtype)
            else:
                from scipy.io import whosmat
                shape,kind=next((shape,k)for key,shape,k in whosmat(dest)if key=="Im_therm")
            assert len(shape)==3 and shape[0]>=460 and shape[1]>=620
            info[file]=dict(size=size,sha256=digest(dest),shape=list(shape),dtype=kind)
            print("complete",file,shape,kind,flush=True)
    finally:
        assert r.free(r.uid)==0
    assert len(info)>0
    ar.put(root/"contents.json",dict(source=proof,files=info))
    print("end",which,len(info),flush=True)


if __name__=="__main__":
    home,item,library=sys.argv[1:]
    so=Path(library).resolve(strict=True)
    convert(Path(home),item,so)
