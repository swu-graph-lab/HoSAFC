#!/usr/bin/env python3
"""Train and evaluate HoSAFC on one or more benchmark datasets."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from src.bankio import validate_bank, locate_bank
from src.settings import DATASETS as CONFIG
from src.data_utils import parse_stat_file

ROOT = Path(__file__).resolve().parent
ARGUMENTS = {
    'epochs': '--epochs', 'lr': '--lr', 'weight_decay': '--weight-decay',
    'hidden_dim': '--hidden-dim', 'emb_dim': '--emb-dim',
    'fusion_init': '--fusion-init', 'attr_svd_dim': '--attr-svd-dim',
    'aug_keep1': '--aug-keep1', 'aug_keep2': '--aug-keep2',
    'aug_mode': '--aug-mode', 'aug_min_keep': '--aug-min-keep',
    'aug_strength': '--aug-strength', 'aug_low_q': '--aug-low-q',
    'aug_high_q': '--aug-high-q', 'aug_low_scale': '--aug-low-scale',
    'aug_high_scale': '--aug-high-scale', 'lam_kl': '--lam-kl',
    'lam_ctr': '--lam-ctr', 'lam_hncut': '--lam-hncut',
    'hncut_warmup': '--hncut-warmup', 'ramp_epochs': '--ramp-epochs',
    'kl_warmup': '--kl-warmup', 'kl_ramp_epochs': '--kl-ramp-epochs',
    'ctr_warmup': '--ctr-warmup', 'ctr_ramp_epochs': '--ctr-ramp-epochs',
    'gate_prior_enable': '--gate-prior-enable', 'gate_prior': '--gate-prior',
    'gate_residual_scale': '--gate-residual-scale',
    'lam_ent': '--lam-ent', 'lam_cons': '--lam-cons',
    'eval_every': '--eval-every',
}


def command(ds: str, seed: int, data_root: Path, results_root: Path, device: str, bank: Path):
    conf = CONFIG[ds]
    target = results_root / ds / f'seed{seed}'
    cmd = [sys.executable, '-u', str(ROOT / 'train.py'),
           '--data-dir', str(data_root / ds), '--bank-dir', str(bank),
           '--save-dir', str(target), '--seed', str(seed), '--device', device]
    for key, flag in ARGUMENTS.items():
        value = conf.get(key)
        if value is not None:
            cmd += [flag, str(value)]
    if conf.get('disable_attr_l2norm', False):
        cmd.append('--disable-attr-l2norm')
    return cmd, target


def main() -> int:
    ap = argparse.ArgumentParser(description='HoSAFC experiment runner')
    ap.add_argument('--dataset', choices=[*CONFIG.keys(), 'all'], default='all')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0,1,2,3,4])
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data')
    ap.add_argument('--results-root', type=Path, default=ROOT / 'results')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--check', action='store_true', help='Validate inputs only')
    ap.add_argument('--retry-incomplete', action='store_true',
                    help='Archive existing incomplete runs and restart them')
    ap.add_argument('--continue-on-error', action='store_true')
    args = ap.parse_args()
    datasets = list(CONFIG) if args.dataset == 'all' else [args.dataset]
    data_root = args.data_root.expanduser().resolve()
    results_root = args.results_root.expanduser().resolve()
    banks = {}
    for ds in datasets:
        dataset_dir = data_root / ds
        for required_name in ('stat.txt', 'Edge.txt', 'Attribute_U.txt', 'Label_U.txt'):
            if not (dataset_dir / required_name).is_file():
                raise FileNotFoundError(dataset_dir / required_name)
        if args.check:
            stats = parse_stat_file(str(dataset_dir / 'stat.txt'))
            print(f'[PASS] {ds}: input ready ({stats.num_u} nodes)', flush=True)
            continue
        try:
            locate_bank(dataset_dir)
        except FileNotFoundError:
            print(f'[BUILD] {ds}: preparing relation profiles', flush=True)
            cmd = [sys.executable, '-u', str(ROOT / 'prepare_relations.py'),
                   '--dataset', ds, '--data-root', str(data_root), '--backend', 'auto']
            subprocess.run(cmd, cwd=ROOT, check=True)
        bank, meta, stats = validate_bank(
            data_root / ds,
            expected_topk=int(CONFIG[ds]['bank_top_s']),
            expected_keep_self=bool(CONFIG[ds]['bank_keep_self']),
        )
        banks[ds] = bank
        print(f'[PASS] {ds}: input ready', flush=True)
    if args.check:
        return 0
    errors = []
    for ds in datasets:
        for seed in args.seeds:
            cmd, dest = command(ds, seed, data_root, results_root, args.device, banks[ds])
            if (dest / 'summary.json').is_file():
                print(f'[SKIP] {ds} seed={seed}: completed', flush=True)
                continue
            if dest.exists() and not args.retry_incomplete:
                print(f'[ERROR] Incomplete run exists: {dest}. Use --retry-incomplete to archive and restart.',flush=True)
                errors.append(f'{ds} seed={seed}: incomplete output exists')
                if not args.continue_on_error:
                    return 1
                continue
            if dest.exists():
                archive = dest.parent / '.incomplete' / f'{dest.name}_{datetime.now():%Y%m%d_%H%M%S}'
                archive.parent.mkdir(parents=True,exist_ok=True)
                if archive.exists():
                    raise FileExistsError(archive)
                dest.rename(archive)
                print(f'[ARCHIVE] {dest} -> {archive}',flush=True)
            dest.mkdir(parents=True,exist_ok=False)
            print(f'[START] {ds} seed={seed}',flush=True)
            env = os.environ.copy()
            env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH','')
            with (dest / 'train.log').open('w',encoding='utf-8') as log:
                result = subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode or not (dest / 'summary.json').is_file():
                print(f'[FAILED] {ds} seed={seed}: see {dest / "train.log"}',flush=True)
                errors.append(f'{ds} seed={seed} failed')
                if not args.continue_on_error:
                    return 1
            else:
                print(f'[DONE] {ds} seed={seed}: {dest / "summary.json"}',flush=True)
    print('[COMPLETE]', 'all requested runs succeeded or were already complete' if not errors else f'{len(errors)} failures', flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
