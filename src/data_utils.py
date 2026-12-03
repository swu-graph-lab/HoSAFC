from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


@dataclass
class DatasetStats:
    num_u: int
    num_v: int
    num_a: int
    num_edges_uv: int | None = None


def parse_stat_file(stat_path: str) -> DatasetStats:
    if not os.path.exists(stat_path):
        raise FileNotFoundError(stat_path)
    text = open(stat_path, 'r', encoding='utf-8').read().strip()
    pairs = dict(re.findall(r'([uvam])\s*=\s*(\d+)', text))
    if not {'u', 'v', 'a'}.issubset(pairs):
        raise ValueError(f'Could not parse stat.txt: {text!r}')
    return DatasetStats(
        num_u=int(pairs['u']),
        num_v=int(pairs['v']),
        num_a=int(pairs['a']),
        num_edges_uv=int(pairs['m']) if 'm' in pairs else None,
    )


def _load_triplets(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    arr = np.loadtxt(path)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def load_bipartite_uv(edge_path: str, num_u: int, num_v: int) -> sp.csr_matrix:
    arr = _load_triplets(edge_path)
    if arr.shape[1] < 2:
        raise ValueError(f'Edge file must have at least 2 columns: {edge_path}')
    rows = arr[:, 0].astype(np.int64)
    cols = arr[:, 1].astype(np.int64)
    data = arr[:, 2].astype(np.float64) if arr.shape[1] >= 3 else np.ones_like(rows, dtype=np.float64)
    return sp.coo_matrix((data, (rows, cols)), shape=(num_u, num_v), dtype=np.float64).tocsr()


def load_attribute_matrix(attr_path: str, num_u: int, num_a: int) -> sp.csr_matrix:
    arr = _load_triplets(attr_path)
    if arr.shape[1] < 2:
        raise ValueError(f'Attribute file must have at least 2 columns: {attr_path}')
    rows = arr[:, 0].astype(np.int64)
    cols = arr[:, 1].astype(np.int64)
    data = arr[:, 2].astype(np.float64) if arr.shape[1] >= 3 else np.ones_like(rows, dtype=np.float64)
    return sp.coo_matrix((data, (rows, cols)), shape=(num_u, num_a), dtype=np.float64).tocsr()


def load_labels(label_path: str, num_u: int) -> np.ndarray:
    arr = _load_triplets(label_path)
    if arr.shape[1] < 2:
        raise ValueError(f'Label file must have at least 2 columns: {label_path}')
    idx = arr[:, 0].astype(np.int64)
    y = arr[:, 1].astype(np.int64)
    labels = np.full(num_u, -1, dtype=np.int64)
    labels[idx] = y
    if np.any(labels < 0):
        raise ValueError('Some U nodes are missing labels.')
    return labels


def row_normalize_csr(mat: sp.csr_matrix, eps: float = 1e-12) -> sp.csr_matrix:
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sum)
    mask = row_sum > eps
    inv[mask] = 1.0 / row_sum[mask]
    return (sp.diags(inv) @ mat).tocsr()


class SparseBank:
    def __init__(self, names: List[str], out_mats: List[sp.csr_matrix], in_mats: List[sp.csr_matrix], meta: Dict):
        self.names = names
        self.out_mats = out_mats
        self.in_mats = in_mats
        self.meta = meta


def load_relation_bank(bank_dir: str) -> SparseBank:
    meta_path = os.path.join(bank_dir, 'meta.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(meta_path)
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    names, out_mats, in_mats = [], [], []
    for view in meta['views']:
        names.append(view['name'])
        out_mats.append(sp.load_npz(os.path.join(bank_dir, view['out_file'])).tocsr())
        in_mats.append(sp.load_npz(os.path.join(bank_dir, view['in_file'])).tocsr())
    return SparseBank(names=names, out_mats=out_mats, in_mats=in_mats, meta=meta)


def reduce_attribute_matrix(
    X: sp.csr_matrix,
    svd_dim: int | None = None,
    random_state: int = 0,
    l2_normalize: bool = True,
) -> tuple[sp.csr_matrix, Dict]:
    orig_dim = int(X.shape[1])
    if svd_dim is None or svd_dim <= 0 or svd_dim >= orig_dim:
        return X.tocsr(), {
            'applied': False,
            'orig_dim': orig_dim,
            'new_dim': orig_dim,
            'explained_variance_ratio': None,
        }

    svd = TruncatedSVD(n_components=svd_dim, random_state=random_state)
    X_red = svd.fit_transform(X)
    if l2_normalize:
        X_red = normalize(X_red, norm='l2')
    X_red = sp.csr_matrix(X_red.astype(np.float32))
    return X_red, {
        'applied': True,
        'orig_dim': orig_dim,
        'new_dim': int(svd_dim),
        'explained_variance_ratio': float(np.sum(svd.explained_variance_ratio_)),
    }


def scipy_csr_to_torch_sparse(mat: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    coo = mat.tocoo()
    i = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
    v = torch.tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(i, v, torch.Size(coo.shape), device=device).coalesce()


def scipy_csr_to_torch_dense(mat: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    return torch.tensor(mat.toarray(), dtype=torch.float32, device=device)


def build_struct_side_feature(B: sp.csr_matrix, X: sp.csr_matrix) -> np.ndarray:
    dv = np.asarray(B.sum(axis=0)).ravel()
    dv_inv = np.zeros_like(dv)
    dv_inv[dv > 0] = 1.0 / dv[dv > 0]
    Xv = sp.diags(dv_inv) @ B.T @ X

    du = np.asarray(B.sum(axis=1)).ravel()
    du_inv = np.zeros_like(du)
    du_inv[du > 0] = 1.0 / du[du > 0]
    U_from_V = sp.diags(du_inv) @ B @ Xv
    return U_from_V.toarray().astype(np.float32)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
