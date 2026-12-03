
from __future__ import annotations

from typing import Dict, List, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def target_distribution(q: torch.Tensor) -> torch.Tensor:
    weight = (q ** 2) / (q.sum(0, keepdim=True) + 1e-12)
    return (weight.t() / (weight.sum(1) + 1e-12)).t()


def matmul_adj(adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.sparse.mm(adj, x) if adj.is_sparse else torch.mm(adj, x)


def _to_dense(adj: torch.Tensor) -> torch.Tensor:
    return adj.to_dense() if adj.is_sparse else adj


def sparse_dropout(adj: torch.Tensor, keep_prob: float) -> torch.Tensor:
    if keep_prob >= 1.0:
        return adj
    if adj.is_sparse:
        idx = adj.indices()
        val = adj.values()
        mask = (torch.rand_like(val) < keep_prob)
        idx = idx[:, mask]
        val = val[mask] / max(keep_prob, 1e-8)
        return torch.sparse_coo_tensor(idx, val, adj.shape, device=adj.device).coalesce()
    mask = (torch.rand_like(adj) < keep_prob).to(adj.dtype)
    return adj * mask / max(keep_prob, 1e-8)


def compute_view_confidence(views: List[torch.Tensor]) -> torch.Tensor:
    dense_views = torch.stack([_to_dense(v) for v in views], dim=0)
    mean = dense_views.mean(dim=0)
    mean_score = mean / mean.max().clamp_min(1e-12)
    if dense_views.size(0) == 1:
        return mean_score.clamp(0.0, 1.0)
    var = ((dense_views - mean.unsqueeze(0)) ** 2).mean(dim=0)
    agree = 1.0 - var / var.max().clamp_min(1e-12)
    conf = 0.5 * mean_score + 0.5 * agree
    return conf.clamp(0.0, 1.0)


def _safe_quantile(x: torch.Tensor, q: float, max_samples: int = 100_000) -> torch.Tensor:
    flat = x.reshape(-1)
    if flat.numel() > max_samples:
        # CPU sampling to reduce GPU memory pressure.
        idx = torch.randint(0, flat.numel(), (max_samples,), device='cpu')
        flat = flat.detach().reshape(-1).cpu()[idx]
        return torch.quantile(flat.float(), q).to(x.device)
    return torch.quantile(flat.float(), q)


def relation_guided_augment(
    adj: torch.Tensor,
    keep_prob: float,
    confidence: torch.Tensor | None,
    mode: str = 'none',
    min_keep: float = 0.50,
    strength: float = 0.25,
    low_q: float = 0.20,
    high_q: float = 0.80,
    low_scale: float = 0.65,
    high_scale: float = 1.20,
) -> torch.Tensor:
    if mode == 'none' or keep_prob >= 1.0:
        return adj
    if mode == 'uniform' or confidence is None:
        return sparse_dropout(adj, keep_prob)

    dense_adj = _to_dense(adj)
    conf = confidence.to(dense_adj.dtype).clamp(0.0, 1.0)
    low_thr = _safe_quantile(conf, low_q)
    high_thr = _safe_quantile(conf, high_q)

    keep = torch.full_like(conf, float(keep_prob))
    low_mask = conf <= low_thr
    high_mask = conf >= high_thr
    mid_mask = (~low_mask) & (~high_mask)

    keep[low_mask] = keep_prob * low_scale
    keep[high_mask] = keep_prob * high_scale
    if bool(mid_mask.any()):
        mid_denom = (high_thr - low_thr).clamp_min(1e-8)
        mid_norm = (conf[mid_mask] - low_thr) / mid_denom
        keep[mid_mask] = keep_prob * (low_scale + (high_scale - low_scale) * mid_norm)

    keep = keep + strength * (conf - conf.mean())
    keep = keep.clamp(min_keep, 1.0)
    mask = (torch.rand_like(dense_adj) < keep).to(dense_adj.dtype)
    return dense_adj * mask / keep.clamp_min(1e-8)


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim = torch.mm(z1, z2.t()) / tau
    lbl = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))


class SparseLinearProp(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return matmul_adj(adj, self.lin(x))


class BranchEncoder(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, emb_dim: int):
        super().__init__()
        self.enc_out1 = SparseLinearProp(in_dim, hid_dim)
        self.enc_out2 = SparseLinearProp(hid_dim, emb_dim)
        self.enc_in1 = SparseLinearProp(in_dim, hid_dim)
        self.enc_in2 = SparseLinearProp(hid_dim, emb_dim)

    def encode_once(self, x: torch.Tensor, adj: torch.Tensor, direction: str) -> torch.Tensor:
        if direction == 'out':
            h = F.relu(self.enc_out1(x, adj))
            z = self.enc_out2(h, adj)
        else:
            h = F.relu(self.enc_in1(x, adj))
            z = self.enc_in2(h, adj)
        return z

    def forward(self, x: torch.Tensor, out_mix: torch.Tensor, in_mix: torch.Tensor) -> torch.Tensor:
        z_out = self.encode_once(x, out_mix, 'out')
        z_in = self.encode_once(x, in_mix, 'in')
        return F.normalize(0.5 * (z_out + z_in), p=2, dim=1)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class HoSAFCModel(nn.Module):
    def __init__(
        self,
        attr_dim: int,
        struct_dim: int,
        hid_dim: int,
        emb_dim: int,
        n_clusters: int,
        tau: float = 0.5,
        fusion_init: float = 0.5,
        aug_mode: str = 'strong_confidence',
        aug_min_keep: float = 0.45,
        aug_strength: float = 0.35,
        aug_low_q: float = 0.20,
        aug_high_q: float = 0.80,
        aug_low_scale: float = 0.65,
        aug_high_scale: float = 1.20,
    ):
        super().__init__()
        self.attr_dim = int(attr_dim)
        self.struct_dim = int(struct_dim)
        self.attr_branch = BranchEncoder(attr_dim, hid_dim, emb_dim)
        self.struct_branch = BranchEncoder(struct_dim, hid_dim, emb_dim)
        self.attr_view_logits = nn.Parameter(torch.zeros(2))
        self.struct_view_logits = nn.Parameter(torch.zeros(2))
        self.cluster_centers = nn.Parameter(torch.randn(n_clusters, emb_dim))
        nn.init.xavier_uniform_(self.cluster_centers)
        self.fusion_gate = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, 1),
        )
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.constant_(self.fusion_gate[-1].bias, _logit(fusion_init))
        self.tau = tau
        self.aug_mode = aug_mode
        self.aug_min_keep = aug_min_keep
        self.aug_strength = aug_strength
        self.aug_low_q = aug_low_q
        self.aug_high_q = aug_high_q
        self.aug_low_scale = aug_low_scale
        self.aug_high_scale = aug_high_scale

    def soft_assign(self, z: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(z, self.cluster_centers, p=2) ** 2
        q = 1.0 / (1.0 + dist)
        return q / (q.sum(dim=1, keepdim=True) + 1e-12)

    def _mix_group(self, views: List[torch.Tensor], logits: torch.Tensor, keep_prob: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(views) == 0:
            raise ValueError('Each branch must have at least one relation view.')
        dense_views = [_to_dense(v) for v in views]
        w = torch.softmax(logits[:len(dense_views)], dim=0)
        mix = None
        for i, a in enumerate(dense_views):
            mix = w[i] * a if mix is None else mix + w[i] * a
        conf = compute_view_confidence(dense_views)
        aug_mode = 'confidence' if self.aug_mode == 'strong_confidence' else self.aug_mode
        mix = relation_guided_augment(
            mix,
            keep_prob=keep_prob,
            confidence=conf,
            mode=aug_mode,
            min_keep=self.aug_min_keep,
            strength=self.aug_strength,
            low_q=self.aug_low_q,
            high_q=self.aug_high_q,
            low_scale=self.aug_low_scale,
            high_scale=self.aug_high_scale,
        )
        row_conf = conf.mean(dim=1)
        return mix, row_conf, w

    def _encode_branch(self, x: torch.Tensor, out_views: List[torch.Tensor], in_views: List[torch.Tensor], logits: torch.Tensor, keep_prob: float, branch: str):
        out_mix, out_row_conf, w = self._mix_group(out_views, logits, keep_prob=keep_prob)
        in_mix, in_row_conf, _ = self._mix_group(in_views, logits, keep_prob=keep_prob)
        branch_model = self.attr_branch if branch == 'attr' else self.struct_branch
        z = branch_model(x, out_mix, in_mix)
        row_conf = 0.5 * (out_row_conf + in_row_conf)
        return z, out_mix, in_mix, row_conf, w

    def fuse(self, z_attr: torch.Tensor, z_struct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.fusion_gate(torch.cat([z_attr, z_struct], dim=1)))
        z = gate * z_attr + (1.0 - gate) * z_struct
        return F.normalize(z, p=2, dim=1), gate

    def forward(
        self,
        x_attr: torch.Tensor,
        x_struct: torch.Tensor,
        attr_out_views: List[torch.Tensor],
        attr_in_views: List[torch.Tensor],
        struct_out_views: List[torch.Tensor],
        struct_in_views: List[torch.Tensor],
        keep_prob: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        z_attr, p_attr_out, p_attr_in, attr_row_conf, attr_w = self._encode_branch(
            x_attr, attr_out_views, attr_in_views, self.attr_view_logits, keep_prob, branch='attr'
        )
        z_struct, p_struct_out, p_struct_in, struct_row_conf, struct_w = self._encode_branch(
            x_struct, struct_out_views, struct_in_views, self.struct_view_logits, keep_prob, branch='struct'
        )
        z, gate = self.fuse(z_attr, z_struct)
        q = self.soft_assign(z)
        q_attr = self.soft_assign(z_attr)
        q_struct = self.soft_assign(z_struct)
        return {
            'z': z,
            'q': q,
            'z_attr': z_attr,
            'z_struct': z_struct,
            'q_attr': q_attr,
            'q_struct': q_struct,
            'p_attr_out': p_attr_out,
            'p_attr_in': p_attr_in,
            'p_struct_out': p_struct_out,
            'p_struct_in': p_struct_in,
            'attr_row_conf': attr_row_conf,
            'struct_row_conf': struct_row_conf,
            'gate': gate,
            'attr_weights': attr_w,
            'struct_weights': struct_w,
        }


def assignment_agreement(q_a: torch.Tensor, q_s: torch.Tensor) -> torch.Tensor:
    sim = (q_a * q_s).sum(dim=1)
    return sim.clamp(0.0, 1.0)


def reliability_vector(outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    agree = assignment_agreement(outputs['q_attr'], outputs['q_struct'])
    conf = 0.5 * (outputs['attr_row_conf'] + outputs['struct_row_conf'])
    rel = 0.5 * agree + 0.5 * conf
    return rel.clamp(0.05, 1.0)


def symmetrize_affinity(p_out: torch.Tensor, p_in: torch.Tensor) -> torch.Tensor:
    s = 0.5 * (p_out + p_in.t())
    s = 0.5 * (s + s.t())
    return s.clamp_min(0.0)


def degree_from_affinity(s: torch.Tensor) -> torch.Tensor:
    d = s.sum(dim=1)
    return d.clamp_min(1e-8)


def node_reliability(
    q_attr: torch.Tensor,
    q_struct: torch.Tensor,
    attr_row_conf: torch.Tensor,
    struct_row_conf: torch.Tensor,
    eps: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    agree = assignment_agreement(q_attr, q_struct)
    conf = 0.5 * (attr_row_conf + struct_row_conf)
    rel = (0.5 * agree + 0.5 * conf).clamp(eps, 1.0)
    return rel, agree, conf


def soft_assoc(
    q: torch.Tensor,
    s: torch.Tensor,
    d: torch.Tensor,
    r: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    if r is None:
        q_tilde = q
    else:
        q_tilde = q * r.clamp_min(eps).sqrt().unsqueeze(1)
    a = q_tilde.t() @ s @ q_tilde
    vol = q_tilde.t() @ (d.unsqueeze(1) * q_tilde)
    k = vol.size(0)
    assoc = torch.trace(a @ torch.linalg.inv(vol + eps * torch.eye(k, device=q.device, dtype=q.dtype)))
    return assoc


def branch_aware_hncut_loss(
    q: torch.Tensor,
    q_attr: torch.Tensor,
    q_struct: torch.Tensor,
    p_attr_out: torch.Tensor,
    p_attr_in: torch.Tensor,
    p_struct_out: torch.Tensor,
    p_struct_in: torch.Tensor,
    attr_row_conf: torch.Tensor,
    struct_row_conf: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    rel, agree, conf = node_reliability(q_attr, q_struct, attr_row_conf, struct_row_conf)

    s_attr = symmetrize_affinity(p_attr_out, p_attr_in)
    s_struct = symmetrize_affinity(p_struct_out, p_struct_in)
    d_attr = degree_from_affinity(s_attr)
    d_struct = degree_from_affinity(s_struct)

    assoc_attr = soft_assoc(q, s_attr, d_attr, r=rel, eps=eps)
    assoc_struct = soft_assoc(q, s_struct, d_struct, r=rel, eps=eps)

    k = q.size(1)
    gate_mean = gate.mean().detach()
    omega_attr = gate_mean
    omega_struct = 1.0 - gate_mean

    l_attr = k - assoc_attr
    l_struct = k - assoc_struct
    loss = omega_attr * l_attr + omega_struct * l_struct
    stat = {
        'assoc_attr': float(assoc_attr.item()),
        'assoc_struct': float(assoc_struct.item()),
        'omega_attr': float(omega_attr.item()),
        'omega_struct': float(omega_struct.item()),
        'rel_mean': float(rel.mean().item()),
        'agree_mean': float(agree.mean().item()),
        'conf_mean': float(conf.mean().item()),
    }
    return loss, stat


def entropy_balance_loss(q: torch.Tensor) -> torch.Tensor:
    p = q.mean(dim=0).clamp_min(1e-12)
    return (p * p.log()).sum()


def branch_consistency_loss(
    z_attr: torch.Tensor,
    z_struct: torch.Tensor,
    gate: torch.Tensor,
    reliability: torch.Tensor,
) -> torch.Tensor:
    # weak consistency: only penalize uncertain / fusion-region nodes
    g = gate.squeeze(1)
    fusion_weight = 4.0 * g * (1.0 - g)
    w = (fusion_weight * reliability).detach()
    diff = (z_attr - z_struct).pow(2).sum(dim=1)
    return (w * diff).sum() / w.sum().clamp_min(1e-8)


def hosafc_loss(
    model: HoSAFCModel,
    out1: Dict[str, torch.Tensor],
    out2: Dict[str, torch.Tensor],
    lam_ctr: float = 0.20,
    lam_kl: float = 0.10,
    lam_hncut: float = 0.10,
    lam_ent: float = 0.02,
    lam_cons: float = 0.05,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    q = 0.5 * (out1['q'] + out2['q'])
    p_tgt = target_distribution(q).detach()

    rel1 = reliability_vector(out1)
    rel2 = reliability_vector(out2)

    loss_ctr = info_nce_loss(out1['z'], out2['z'], tau=model.tau)
    loss_kl = 0.5 * (
        F.kl_div((out1['q'] + 1e-12).log(), p_tgt, reduction='batchmean') +
        F.kl_div((out2['q'] + 1e-12).log(), p_tgt, reduction='batchmean')
    )

    loss_hncut1, stat_h1 = branch_aware_hncut_loss(
        out1['q'], out1['q_attr'], out1['q_struct'],
        out1['p_attr_out'], out1['p_attr_in'],
        out1['p_struct_out'], out1['p_struct_in'],
        out1['attr_row_conf'], out1['struct_row_conf'],
        out1['gate'],
    )
    loss_hncut2, stat_h2 = branch_aware_hncut_loss(
        out2['q'], out2['q_attr'], out2['q_struct'],
        out2['p_attr_out'], out2['p_attr_in'],
        out2['p_struct_out'], out2['p_struct_in'],
        out2['attr_row_conf'], out2['struct_row_conf'],
        out2['gate'],
    )
    loss_hncut = 0.5 * (loss_hncut1 + loss_hncut2)

    loss_ent = 0.5 * (entropy_balance_loss(out1['q']) + entropy_balance_loss(out2['q']))
    loss_cons = 0.5 * (
        branch_consistency_loss(out1['z_attr'], out1['z_struct'], out1['gate'], rel1) +
        branch_consistency_loss(out2['z_attr'], out2['z_struct'], out2['gate'], rel2)
    )

    loss = lam_ctr * loss_ctr + lam_kl * loss_kl + lam_hncut * loss_hncut + lam_ent * loss_ent + lam_cons * loss_cons

    stat = {
        'loss': float(loss.item()),
        'ctr': float(loss_ctr.item()),
        'kl': float(loss_kl.item()),
        'hncut': float(loss_hncut.item()),
        'ent': float(loss_ent.item()),
        'cons': float(loss_cons.item()),
        'assoc_attr': 0.5 * (stat_h1['assoc_attr'] + stat_h2['assoc_attr']),
        'assoc_struct': 0.5 * (stat_h1['assoc_struct'] + stat_h2['assoc_struct']),
        'omega_attr': 0.5 * (stat_h1['omega_attr'] + stat_h2['omega_attr']),
        'omega_struct': 0.5 * (stat_h1['omega_struct'] + stat_h2['omega_struct']),
        'rel_mean': 0.5 * (stat_h1['rel_mean'] + stat_h2['rel_mean']),
        'agree_mean': 0.5 * (stat_h1['agree_mean'] + stat_h2['agree_mean']),
        'conf_mean': 0.5 * (stat_h1['conf_mean'] + stat_h2['conf_mean']),
        'gate_mean': float(0.5 * (out1['gate'].mean().item() + out2['gate'].mean().item())),
    }
    return loss, stat
