from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

from .data_utils import row_normalize_csr

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


DEFAULT_VIEWS: Sequence[Tuple[str, float, float]] = (
    ('ls', 0.30, 0.15),
    ('gs', 0.10, 0.15),
    ('la', 0.30, 0.85),
    ('ga', 0.10, 0.85),
)


def torch_cuda_available() -> bool:
    return (torch is not None) and bool(torch.cuda.is_available())


# -----------------------------------------------------------------------------
# Explicit relation operators
# -----------------------------------------------------------------------------
def _scipy_csr_to_torch_sparse_csr(mat: sp.csr_matrix, device: str, dtype=None):
    if torch is None:
        raise ImportError('PyTorch is required for the CUDA backend.')
    if dtype is None:
        dtype = torch.float64
    mat = mat.tocsr()
    crow = torch.from_numpy(mat.indptr.astype(np.int64, copy=False))
    col = torch.from_numpy(mat.indices.astype(np.int64, copy=False))
    val = torch.from_numpy(mat.data.astype(np.float64, copy=False))
    if dtype == torch.float32:
        val = val.float()
    else:
        val = val.double()
    ts = torch.sparse_csr_tensor(crow, col, val, size=mat.shape, dtype=dtype)
    return ts.to(device)


class _BiSideIndex:
    def __init__(self, mat: sp.csr_matrix):
        self.csr = mat.tocsr().astype(np.float64)
        self.csc = mat.tocsc().astype(np.float64)
        self.row_ptr = self.csr.indptr
        self.row_idx = self.csr.indices
        self.row_val = self.csr.data
        self.col_ptr = self.csc.indptr
        self.col_idx = self.csc.indices
        self.col_val = self.csc.data
        self.row_sum = np.asarray(self.csr.sum(axis=1)).ravel().astype(np.float64)
        self.col_sum = np.asarray(self.csr.sum(axis=0)).ravel().astype(np.float64)
        self.nnz = int(self.csr.nnz)


def _apply_pt_single(idx: _BiSideIndex, vec_u: np.ndarray) -> np.ndarray:
    """Apply (D_u^{-1} B D_v^{-1} B^T)^T vec_u without materializing UxU."""
    tmp_u = np.zeros_like(vec_u, dtype=np.float64)
    nz = idx.row_sum > 0
    tmp_u[nz] = vec_u[nz] / idx.row_sum[nz]
    tmp_side = idx.csr.T @ tmp_u
    side_nz = idx.col_sum > 0
    tmp_side[side_nz] = tmp_side[side_nz] / idx.col_sum[side_nz]
    tmp_side[~side_nz] = 0.0
    return idx.csr @ tmp_side


def _restart_pi_step_single(idx_b: _BiSideIndex, idx_x: _BiSideIndex, vec_u: np.ndarray, beta: float) -> np.ndarray:
    out_b = _apply_pt_single(idx_b, vec_u)
    out_x = _apply_pt_single(idx_x, vec_u)
    return (1.0 - beta) * out_b + beta * out_x


def _ppr_vector_from_bi_implicit(src: int,
                                 idx_b: _BiSideIndex,
                                 idx_x: _BiSideIndex,
                                 alpha: float,
                                 beta: float,
                                 max_iter: int,
                                 tol: float) -> np.ndarray:
    n = idx_b.csr.shape[0]
    e = np.zeros(n, dtype=np.float64)
    e[src] = 1.0
    p = e.copy()
    for _ in range(max_iter):
        p_next = alpha * e + (1.0 - alpha) * _restart_pi_step_single(idx_b, idx_x, p, beta)
        if np.abs(p_next - p).sum() < tol:
            p = p_next
            break
        p = p_next
    s = p.sum()
    return p / s if s > 0 else np.full(n, 1.0 / n, dtype=np.float64)


def _topk_row_from_src_pi_implicit(src: int,
                                   idx_b: _BiSideIndex,
                                   idx_x: _BiSideIndex,
                                   alpha: float,
                                   beta: float,
                                   topk: int,
                                   max_iter: int,
                                   tol: float,
                                   keep_self: bool) -> Tuple[int, np.ndarray, np.ndarray]:
    p = _ppr_vector_from_bi_implicit(
        src=src,
        idx_b=idx_b,
        idx_x=idx_x,
        alpha=alpha,
        beta=beta,
        max_iter=max_iter,
        tol=tol,
    )
    if not keep_self:
        p[src] = 0.0
    n = p.shape[0]
    k = min(topk, n)
    if k < n:
        idx = np.argpartition(-p, kth=k - 1)[:k]
        order = idx[np.argsort(-p[idx])]
    else:
        order = np.argsort(-p)
    values = p[order]
    mask = values > 0
    return src, order[mask].astype(np.int32, copy=False), values[mask].astype(np.float64, copy=False)


def build_topk_relation_graph_pi_implicit(B: sp.csr_matrix,
                                      X: sp.csr_matrix,
                                      alpha: float,
                                      beta: float,
                                      topk: int,
                                      max_iter: int = 100,
                                      tol: float = 1e-9,
                                      keep_self: bool = True,
                                      workers: int = 1,
                                      engine: str = 'thread',
                                      verbose_every: int = 100) -> sp.csr_matrix:
    n = B.shape[0]
    idx_b = _BiSideIndex(B)
    idx_x = _BiSideIndex(X)

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    if workers <= 1:
        for src in range(n):
            if verbose_every and (src % verbose_every == 0 or src == n - 1):
                print(f'  [PI-implicit-CPU] source {src + 1}/{n}', flush=True)
            s, order, values = _topk_row_from_src_pi_implicit(
                src=src,
                idx_b=idx_b,
                idx_x=idx_x,
                alpha=alpha,
                beta=beta,
                topk=topk,
                max_iter=max_iter,
                tol=tol,
                keep_self=keep_self,
            )
            rows.extend([s] * len(order))
            cols.extend(order.tolist())
            data.extend(values.tolist())
    else:
        executor_cls = ThreadPoolExecutor if engine == 'thread' else ProcessPoolExecutor
        completed = 0
        with executor_cls(max_workers=workers) as ex:
            futures = [
                ex.submit(
                    _topk_row_from_src_pi_implicit,
                    src, idx_b, idx_x, alpha, beta, topk, max_iter, tol, keep_self,
                )
                for src in range(n)
            ]
            for fut in as_completed(futures):
                s, order, values = fut.result()
                rows.extend([s] * len(order))
                cols.extend(order.tolist())
                data.extend(values.tolist())
                completed += 1
                if verbose_every and (completed % verbose_every == 0 or completed == n):
                    print(f'  [PI-implicit-CPU] source {completed}/{n}', flush=True)

    mat = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    return row_normalize_csr(mat)


def build_topk_relation_graph_pi_implicit_torch(B: sp.csr_matrix,
                                            X: sp.csr_matrix,
                                            alpha: float,
                                            beta: float,
                                            topk: int,
                                            max_iter: int = 100,
                                            tol: float = 1e-9,
                                            keep_self: bool = True,
                                            verbose_every: int = 100,
                                            batch_size: int = 128,
                                            device: str = 'cuda') -> sp.csr_matrix:
    if torch is None:
        raise ImportError('PyTorch is not installed, so the CUDA PI backend is unavailable.')
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'Requested CUDA device {device}, but torch.cuda.is_available() is False.')

    B = B.tocsr().astype(np.float64)
    X = X.tocsr().astype(np.float64)
    n = B.shape[0]
    k = min(topk, n)
    batch_size = max(1, min(batch_size, n))

    # Using float32 on GPU is typically much faster and sufficient for bank building.
    dtype = torch.float32 if dev.type == 'cuda' else torch.float64
    tol_t = float(tol)

    B_t = _scipy_csr_to_torch_sparse_csr(B, device=device, dtype=dtype)
    BT_t = _scipy_csr_to_torch_sparse_csr(B.T.tocsr(), device=device, dtype=dtype)
    X_t = _scipy_csr_to_torch_sparse_csr(X, device=device, dtype=dtype)
    XT_t = _scipy_csr_to_torch_sparse_csr(X.T.tocsr(), device=device, dtype=dtype)

    du_b = torch.from_numpy(np.asarray(B.sum(axis=1)).ravel().astype(np.float64)).to(device=dev, dtype=dtype)
    dv_b = torch.from_numpy(np.asarray(B.sum(axis=0)).ravel().astype(np.float64)).to(device=dev, dtype=dtype)
    du_x = torch.from_numpy(np.asarray(X.sum(axis=1)).ravel().astype(np.float64)).to(device=dev, dtype=dtype)
    dv_x = torch.from_numpy(np.asarray(X.sum(axis=0)).ravel().astype(np.float64)).to(device=dev, dtype=dtype)

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []

    def apply_pt_batch(p_batch: torch.Tensor) -> torch.Tensor:
        # p_batch: [bsz, n]
        pb = p_batch / torch.clamp(du_b, min=1e-12)
        tmp_v_b = torch.sparse.mm(BT_t, pb.T).T
        tmp_v_b = tmp_v_b / torch.clamp(dv_b, min=1e-12)
        out_b = torch.sparse.mm(B_t, tmp_v_b.T).T

        px = p_batch / torch.clamp(du_x, min=1e-12)
        tmp_v_x = torch.sparse.mm(XT_t, px.T).T
        tmp_v_x = tmp_v_x / torch.clamp(dv_x, min=1e-12)
        out_x = torch.sparse.mm(X_t, tmp_v_x.T).T

        return (1.0 - beta) * out_b + beta * out_x

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bsz = end - start
        if verbose_every and ((start == 0) or (end == n) or ((start // batch_size) % max(1, verbose_every // max(1, batch_size)) == 0)):
            print(f'  [PI-implicit-CUDA] source {start + 1}-{end}/{n}', flush=True)

        src = torch.arange(start, end, device=dev, dtype=torch.int64)
        row_idx = torch.arange(bsz, device=dev, dtype=torch.int64)
        e = torch.zeros((bsz, n), dtype=dtype, device=dev)
        e[row_idx, src] = 1.0
        p = e.clone()
        done = torch.zeros(bsz, dtype=torch.bool, device=dev)

        for _ in range(max_iter):
            propagated = apply_pt_batch(p)
            p_next_all = alpha * e + (1.0 - alpha) * propagated
            delta = torch.abs(p_next_all - p).sum(dim=1)
            active = ~done
            if bool(active.any()):
                p[active] = p_next_all[active]
            done = done | (delta < tol_t)
            if bool(done.all()):
                break

        s = p.sum(dim=1, keepdim=True)
        nonzero = s.squeeze(1) > 0
        if bool(nonzero.any()):
            p[nonzero] = p[nonzero] / s[nonzero]
        if bool((~nonzero).any()):
            p[~nonzero] = 1.0 / float(n)

        if not keep_self:
            p[row_idx, src] = 0.0

        values, order = torch.topk(p, k=k, dim=1, largest=True, sorted=True)
        mask = values > 0
        order_cpu = order.detach().cpu().numpy().astype(np.int32, copy=False)
        values_cpu = values.detach().cpu().numpy().astype(np.float64, copy=False)
        mask_cpu = mask.detach().cpu().numpy()

        for i, sidx in enumerate(range(start, end)):
            keep = mask_cpu[i]
            if not np.any(keep):
                continue
            rows.extend([sidx] * int(keep.sum()))
            cols.extend(order_cpu[i, keep].tolist())
            data.extend(values_cpu[i, keep].tolist())

        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    mat = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    return row_normalize_csr(mat)


def make_incoming_view(out_mat: sp.csr_matrix) -> sp.csr_matrix:
    return row_normalize_csr(out_mat.T.tocsr())


def save_bank(bank_dir: str, views_meta: List[Dict], out_mats: List[sp.csr_matrix], in_mats: List[sp.csr_matrix], extra_meta: Dict) -> None:
    os.makedirs(bank_dir, exist_ok=True)
    stored_views: List[Dict] = []
    for meta, out_mat, in_mat in zip(views_meta, out_mats, in_mats):
        name = meta['name']
        out_file = f'{name}_out.npz'
        in_file = f'{name}_in.npz'
        sp.save_npz(os.path.join(bank_dir, out_file), out_mat)
        sp.save_npz(os.path.join(bank_dir, in_file), in_mat)
        stored_views.append({
            **meta,
            'out_file': out_file,
            'in_file': in_file,
            'out_nnz': int(out_mat.nnz),
            'in_nnz': int(in_mat.nnz),
        })
    with open(os.path.join(bank_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump({**extra_meta, 'views': stored_views}, f, indent=2, ensure_ascii=False)
