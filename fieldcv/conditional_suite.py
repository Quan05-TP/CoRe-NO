"""Reproduce the local conditional field study from Atlas development views."""
import argparse
from pathlib import Path
import subprocess
import sys
from .conditional_repeat import SEEDS


def run(module, *args):
    subprocess.run([sys.executable, '-B', '-m', 'fieldcv.'+module, *map(str,args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','po-root','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    data = ['--root',args.root,'--po-root',args.po_root]
    pairs = out/'physical_pairs'
    run('shadow_source')
    run('physical_pairs',*data,'--out',pairs)
    run('sparse_pairs',*data,'--pairs',pairs)
    run('airfoil_audit','--root',args.root,'--pairs',pairs)
    pooled = {'history':[], 'controls':[], 'runs':[]}

    def report(name, dirs):
        commands = []
        for group, paths in dirs.items():
            commands.extend(['--'+group,*paths])
        run('conditional_summary',*commands,'--out',out/('conditional_'+name+'.csv'))

    for tag,seeds in [('D',[1103,1109,1117,1123,1129,1151,1153,1163,1171,1181]),
                      ('R',[1201,1213,1217,1223,1229,1231,1237,1249]),('X',SEEDS)]:
        groups = {'history':[], 'controls':[], 'runs':[]}
        modules = ['block_legacy','block_run','bridge_run','range_run','anchor_controls',
                   'identified_run','identified_run']
        for i, module in enumerate(modules):
            flags = ['--anchored'] if i==6 else []
            folder = out/tag/(module+('_anchor' if flags else ''))
            tasks = ['--tasks','PO'] if tag=='X' else []
            run(module,*data,*tasks,'--out',folder,'--seeds',*seeds,*flags)
            key = 'history' if i<4 else ('controls' if i==4 else 'runs')
            groups[key].append(folder)
            if tag!='X':
                pooled[key].append(folder)
        if tag=='X':
            run('conditional_repeat',*groups['runs'],'--out',out/'conditional_X.csv')
            report('X_full',groups)
        else:
            report(tag,groups)
    report('all',pooled)


if __name__=='__main__':
    main()
