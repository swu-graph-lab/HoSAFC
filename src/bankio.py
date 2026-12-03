"""Locate and validate precomputed high-order relation profiles."""
from __future__ import annotations

import json
from pathlib import Path


def locate_bank(dataset_dir: Path) -> Path:
    """Prefer the documented folder; also accept a single existing bank folder."""
    dataset_dir = Path(dataset_dir)
    preferred = dataset_dir / 'relation_bank'
    if (preferred / 'meta.json').is_file():
        return preferred
    candidates = [d for d in dataset_dir.iterdir() if d.is_dir() and (d / 'meta.json').is_file()]
    if not candidates:
        raise FileNotFoundError(f'No relation bank found under {dataset_dir}. See README.md.')
    if len(candidates) != 1:
        raise ValueError(f'Ambiguous relation bank in {dataset_dir}; move the intended bank to relation_bank/.')
    return candidates[0]


def validate_bank(dataset_dir: Path, expected_topk: int, expected_keep_self: bool):
    from .data_utils import parse_stat_file
    d = Path(dataset_dir)
    for name in ('stat.txt', 'Edge.txt', 'Attribute_U.txt', 'Label_U.txt'):
        if not (d / name).is_file():
            raise FileNotFoundError(d / name)
    stats = parse_stat_file(str(d / 'stat.txt'))
    b = locate_bank(d)
    meta = json.loads((b / 'meta.json').read_text(encoding='utf-8'))
    if int(meta['num_u']) != stats.num_u or int(meta['num_v']) != stats.num_v:
        raise ValueError(f'{d.name}: relation bank graph size does not match stat.txt')
    if int(meta.get('topk', -1)) != expected_topk:
        raise ValueError(f'{d.name}: expected topk={expected_topk}, got {meta.get("topk")}')
    if bool(meta.get('keep_self')) != expected_keep_self:
        raise ValueError(f'{d.name}: keep_self mismatch; expected {expected_keep_self}')
    views = meta.get('views', [])
    if len(views) != 4 or {v['name'] for v in views} != {'ls','gs','la','ga'}:
        raise ValueError(f'{d.name}: expected four LS, GS, LA, GA relation profiles')
    for v in views:
        for field in ('out_file','in_file'):
            path = b / v[field]
            if not path.is_file():
                raise FileNotFoundError(path)
    return b, meta, stats
