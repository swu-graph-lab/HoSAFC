#!/usr/bin/env python3
"""Generate the four high-order relation profiles for a benchmark."""
from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path
from src.bankio import locate_bank
from src.settings import DATASETS as CONFIG

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=[*CONFIG,'all'])
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--backend',default='auto',choices=('auto','cuda','cpu'))
    p.add_argument('--gpu-batch-size',type=int,default=128)
    p.add_argument('--force',action='store_true',help='Overwrite a bank by explicitly rebuilding it')
    args=p.parse_args()
    datasets=list(CONFIG) if args.dataset=='all' else [args.dataset]
    for ds in datasets:
        dat=args.data_root/ds
        bank=dat/'relation_bank'
        try:
            existing=locate_bank(dat)
        except FileNotFoundError:
            existing=None
        if existing and not args.force:
            print(f'[SKIP] {ds}: using existing relation bank {existing}',flush=True)
            continue
        if existing and args.force and existing!=bank:
            raise ValueError(f'Existing bank {existing} is not in canonical folder {bank}; refusing ambiguous overwrite')
        cfg=CONFIG[ds]
        cmd=[sys.executable,str(ROOT/'build_relations.py'),
             '--data-dir',str(dat),'--bank-dir',str(bank),
             '--topk',str(cfg['bank_top_s']),
             '--backend',args.backend,
             '--gpu-batch-size',str(args.gpu_batch_size)]
        if cfg['bank_keep_self']:
            cmd.append('--keep-self')
        print(f'[BUILD] {ds}: 4 profiles -> {bank}',flush=True)
        subprocess.run(cmd,check=True)
if __name__=='__main__': main()
