"""Run the complete development panel locally. Never contacts a remote host."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','po-root','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    for part,seeds in [('initial',[1103,1109,1117,1123,1129,1151,1153,1163,1171,1181]),
                       ('repeat',[1201,1213,1217,1223,1229,1231,1237,1249])]:
        runs=[]
        for module in ('block_legacy','block_run','bridge_run','range_run'):
            path=args.out/part/module
            subprocess.run([sys.executable,'-B','-m','fieldcv.'+module,'--root',str(args.root),
                            '--po-root',str(args.po_root),'--out',str(path),
                            '--seeds',*map(str,seeds)],check=True)
            runs.append(str(path))
        for arm in ('bridge','region','overlap'):
            subprocess.run([sys.executable,'-B','-m','fieldcv.block_summary',*runs,
                            '--primary',arm,'--out',str(args.out/part/(arm+'.csv'))],check=True)


if __name__=='__main__':
    main()
