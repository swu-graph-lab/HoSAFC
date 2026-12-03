#!/usr/bin/env python3
"""Check benchmark inputs and optionally existing relation profiles."""
from __future__ import annotations
import argparse
from pathlib import Path
from src.bankio import validate_bank, locate_bank
from src.data_utils import parse_stat_file
from src.settings import DATASETS

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description='Check dataset inputs')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data')
    p.add_argument('--dataset', choices=[*DATASETS, 'all'], default='all')
    args = p.parse_args()
    datasets = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    for ds in datasets:
        d = args.data_root / ds
        for name in ('stat.txt', 'Edge.txt', 'Attribute_U.txt', 'Label_U.txt'):
            if not (d / name).is_file():
                raise FileNotFoundError(d / name)
        stats = parse_stat_file(str(d / 'stat.txt'))
        try:
            locate_bank(d)
        except FileNotFoundError:
            print(f'[PASS] {ds}: {stats.num_u} nodes, relations not precomputed')
        else:
            validate_bank(d, DATASETS[ds]['bank_top_s'], DATASETS[ds]['bank_keep_self'])
            print(f'[PASS] {ds}: {stats.num_u} nodes, relations ready')

if __name__ == '__main__':
    main()
