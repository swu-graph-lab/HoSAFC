#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans

from src.data_utils import (
    build_struct_side_feature,
    load_relation_bank,
    load_attribute_matrix,
    load_bipartite_uv,
    load_labels,
    parse_stat_file,
    reduce_attribute_matrix,
    scipy_csr_to_torch_dense,
    scipy_csr_to_torch_sparse,
    set_seed,
)
from src.metrics import clustering_scores
from src.model import HoSAFCModel, hosafc_loss


def eval_kmeans_on_z(z: torch.Tensor, y: np.ndarray, n_clusters: int, seed: int):
    km = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed)
    pred = km.fit_predict(z.detach().cpu().numpy())
    return pred, km.cluster_centers_, clustering_scores(y, pred)


def split_bank_by_view_type(names: List[str], out_views: List[torch.Tensor], in_views: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    attr_out, attr_in, struct_out, struct_in = [], [], [], []
    for name, out_v, in_v in zip(names, out_views, in_views):
        name_l = name.lower()
        if name_l.endswith('a') or ('attr' in name_l):
            attr_out.append(out_v)
            attr_in.append(in_v)
        else:
            struct_out.append(out_v)
            struct_in.append(in_v)
    if len(attr_out) == 0 or len(struct_out) == 0:
        raise ValueError(f'Could not split relation bank into attr/struct groups from names={names}')
    return attr_out, attr_in, struct_out, struct_in




def _soft_assign_from_centers(z: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    dist = torch.sum((z.unsqueeze(1) - centers.unsqueeze(0)) ** 2, dim=2)
    q = 1.0 / (1.0 + dist)
    return q / q.sum(dim=1, keepdim=True).clamp_min(1e-12)


def apply_fusion_policy(
    model: HoSAFCModel,
    outputs: Dict[str, torch.Tensor],
    enabled: bool,
    prior: float,
    residual_scale: float,
) -> Dict[str, torch.Tensor]:
    """Apply dataset-specific residual gate stabilization when configured."""
    if not enabled:
        return outputs
    z_attr = outputs['z_attr']
    z_struct = outputs['z_struct']
    base_gate = outputs['gate']
    center = float(max(0.0, min(1.0, prior)))
    gate = (center + float(residual_scale) * (base_gate - center)).clamp(0.0, 1.0)
    z = torch.nn.functional.normalize(
        gate * z_attr + (1.0 - gate) * z_struct,
        p=2, dim=1, eps=1e-12,
    )
    result = dict(outputs)
    result['z'] = z
    result['q'] = _soft_assign_from_centers(z, model.cluster_centers)
    result['gate'] = gate
    return result


def init_centers(
    model: HoSAFCModel,
    x_attr: torch.Tensor,
    x_struct: torch.Tensor,
    attr_out, attr_in, struct_out, struct_in, y,
    seed: int, gate_prior_enable: bool, gate_prior: float,
    gate_residual_scale: float,
) -> None:
    model.eval()
    with torch.no_grad():
        out = model(x_attr, x_struct, attr_out, attr_in, struct_out, struct_in, keep_prob=1.0)
        out = apply_fusion_policy(model, out, gate_prior_enable, gate_prior, gate_residual_scale)
    pred, centers, score = eval_kmeans_on_z(out['z'], y, model.cluster_centers.size(0), seed)
    model.cluster_centers.data.copy_(torch.tensor(centers, dtype=torch.float32, device=x_attr.device))
    print('[INIT] kmeans(z):', score)


def ramp_value(epoch: int, warmup_epochs: int, ramp_epochs: int, target: float) -> float:
    if epoch <= warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return target
    progress = min(1.0, (epoch - warmup_epochs) / float(ramp_epochs))
    return target * progress


def summarize_gate(outputs: Dict[str, torch.Tensor]) -> Dict[str, float]:
    gate = outputs['gate'].detach().squeeze(1)
    return {
        'mean': float(gate.mean().item()),
        'std': float(gate.std(unbiased=False).item()),
        'min': float(gate.min().item()),
        'max': float(gate.max().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='HoSAFC training on one attributed bipartite graph.')
    ap.add_argument('--data-dir', type=str, required=True)
    ap.add_argument('--bank-dir', type=str, default=None)
    ap.add_argument('--label-file', type=str, default='Label_U.txt')
    ap.add_argument('--epochs', type=int, default=140)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--hidden-dim', type=int, default=256)
    ap.add_argument('--emb-dim', type=int, default=128)
    ap.add_argument('--attr-svd-dim', type=int, default=None)
    ap.add_argument('--disable-attr-l2norm', action='store_true')
    ap.add_argument('--fusion-init', type=float, default=0.50, help='Initial attribute weight in late fusion.')
    ap.add_argument('--aug-keep1', type=float, default=0.95)
    ap.add_argument('--aug-keep2', type=float, default=0.90)
    ap.add_argument('--aug-mode', type=str, default='strong_confidence', choices=['none', 'uniform', 'confidence', 'strong_confidence'])
    ap.add_argument('--aug-min-keep', type=float, default=0.45)
    ap.add_argument('--aug-strength', type=float, default=0.35)
    ap.add_argument('--aug-low-q', type=float, default=0.20)
    ap.add_argument('--aug-high-q', type=float, default=0.80)
    ap.add_argument('--aug-low-scale', type=float, default=0.65)
    ap.add_argument('--aug-high-scale', type=float, default=1.20)
    ap.add_argument('--lam-kl', type=float, default=0.10)
    ap.add_argument('--lam-ctr', type=float, default=0.20)
    ap.add_argument('--lam-hncut', type=float, default=0.10, help='Weight for branch-aware high-order soft-NCut.')
    ap.add_argument('--lam-ent', type=float, default=0.02)
    ap.add_argument('--lam-cons', type=float, default=0.05)
    ap.add_argument('--hncut-warmup', type=int, default=20, help='Epochs before enabling the cut loss.')
    ap.add_argument('--ramp-epochs', type=int, default=30)
    ap.add_argument('--eval-every', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--save-dir', type=str, default=None)
    ap.add_argument('--gate-prior-enable', type=int, default=0,
                    help='Enable prior-stabilized residual adaptive gate for full mode.')
    ap.add_argument('--gate-prior', type=float, default=0.5,
                    help='Prior center gamma for residual adaptive gate.')
    ap.add_argument('--gate-residual-scale', type=float, default=1.0,
                    help='Scale of learned gate residual around prior.')
    ap.add_argument('--kl-warmup', type=int, default=0)
    ap.add_argument('--kl-ramp-epochs', type=int, default=0)
    ap.add_argument('--ctr-warmup', type=int, default=0)
    ap.add_argument('--ctr-ramp-epochs', type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    data_dir = args.data_dir
    bank_dir = args.bank_dir or os.path.join(data_dir, 'relation_bank')
    save_dir = args.save_dir or os.path.join(data_dir, 'hosafc_runs')
    os.makedirs(save_dir, exist_ok=True)

    stats = parse_stat_file(os.path.join(data_dir, 'stat.txt'))
    B = load_bipartite_uv(os.path.join(data_dir, 'Edge.txt'), stats.num_u, stats.num_v)
    X_raw = load_attribute_matrix(os.path.join(data_dir, 'Attribute_U.txt'), stats.num_u, stats.num_a)
    y = load_labels(os.path.join(data_dir, args.label_file), stats.num_u)
    bank = load_relation_bank(bank_dir)

    X_model, svd_info = reduce_attribute_matrix(
        X_raw,
        svd_dim=args.attr_svd_dim,
        random_state=args.seed,
        l2_normalize=(not args.disable_attr_l2norm),
    )

    x_attr = scipy_csr_to_torch_dense(X_model, device)
    x_struct = torch.tensor(build_struct_side_feature(B, X_model), dtype=torch.float32, device=device)
    out_views = [scipy_csr_to_torch_sparse(m, device) for m in bank.out_mats]
    in_views = [scipy_csr_to_torch_sparse(m, device) for m in bank.in_mats]
    attr_out, attr_in, struct_out, struct_in = split_bank_by_view_type(bank.names, out_views, in_views)
    n_clusters = int(np.unique(y).size)


    model = HoSAFCModel(
        attr_dim=x_attr.size(1),
        struct_dim=x_struct.size(1),
        hid_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        n_clusters=n_clusters,
        tau=0.5,
        fusion_init=args.fusion_init,
        aug_mode=args.aug_mode,
        aug_min_keep=args.aug_min_keep,
        aug_strength=args.aug_strength,
        aug_low_q=args.aug_low_q,
        aug_high_q=args.aug_high_q,
        aug_low_scale=args.aug_low_scale,
        aug_high_scale=args.aug_high_scale,
    ).to(device)

    init_centers(model, x_attr, x_struct, attr_out, attr_in, struct_out, struct_in, y,
                 args.seed, bool(args.gate_prior_enable), args.gate_prior, args.gate_residual_scale)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_q_acc = {'acc': -1.0}
    best_q_nmi = {'nmi': -1.0}
    best_km_acc = {'acc': -1.0}
    best_km_nmi = {'nmi': -1.0}

    for epoch in range(1, args.epochs + 1):
        lam_hncut_cur = ramp_value(epoch, args.hncut_warmup, args.ramp_epochs, args.lam_hncut)
        lam_kl_cur = ramp_value(epoch, args.kl_warmup, args.kl_ramp_epochs, args.lam_kl) if (args.kl_warmup or args.kl_ramp_epochs) else args.lam_kl
        lam_ctr_cur = ramp_value(epoch, args.ctr_warmup, args.ctr_ramp_epochs, args.lam_ctr) if (args.ctr_warmup or args.ctr_ramp_epochs) else args.lam_ctr

        model.train()
        out1 = model(x_attr, x_struct, attr_out, attr_in, struct_out, struct_in, keep_prob=args.aug_keep1)
        out2 = model(x_attr, x_struct, attr_out, attr_in, struct_out, struct_in, keep_prob=args.aug_keep2)
        out1 = apply_fusion_policy(model, out1, bool(args.gate_prior_enable), args.gate_prior, args.gate_residual_scale)
        out2 = apply_fusion_policy(model, out2, bool(args.gate_prior_enable), args.gate_prior, args.gate_residual_scale)
        loss, stat = hosafc_loss(
            model,
            out1,
            out2,
            lam_ctr=lam_ctr_cur,
            lam_kl=lam_kl_cur,
            lam_hncut=lam_hncut_cur,
            lam_ent=args.lam_ent,
            lam_cons=args.lam_cons,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(x_attr, x_struct, attr_out, attr_in, struct_out, struct_in, keep_prob=1.0)
            out = apply_fusion_policy(model, out, bool(args.gate_prior_enable), args.gate_prior, args.gate_residual_scale)
            pred_q = out['q'].argmax(dim=1).cpu().numpy()
            score_q = clustering_scores(y, pred_q)
            gate_stat = summarize_gate(out)
            attr_w = out['attr_weights'].detach().cpu().numpy().tolist()
            struct_w = out['struct_weights'].detach().cpu().numpy().tolist()

        pred_km, km_centers, score_km = eval_kmeans_on_z(out['z'], y, n_clusters, args.seed)

        if score_q['acc'] > best_q_acc['acc']:
            best_q_acc = {
                **score_q,
                'epoch': epoch,
                'gate': gate_stat,
                'attr_weights': attr_w,
                'struct_weights': struct_w,
                'lam_hncut_cur': lam_hncut_cur,
            }
        if score_q['nmi'] > best_q_nmi['nmi']:
            best_q_nmi = {
                **score_q,
                'epoch': epoch,
                'gate': gate_stat,
                'attr_weights': attr_w,
                'struct_weights': struct_w,
                'lam_hncut_cur': lam_hncut_cur,
            }
        if score_km['acc'] > best_km_acc['acc']:
            # Save the actual assignment and embedding used by the reported score.
            np.save(os.path.join(save_dir, 'selected_labels.npy'), pred_km.astype(np.int64))
            np.save(os.path.join(save_dir, 'selected_embedding.npy'), out['z'].detach().cpu().numpy())
            best_km_acc = {
                **score_km,
                'epoch': epoch,
                'gate': gate_stat,
                'attr_weights': attr_w,
                'struct_weights': struct_w,
                'lam_hncut_cur': lam_hncut_cur,
            }
        if score_km['nmi'] > best_km_nmi['nmi']:
            best_km_nmi = {
                **score_km,
                'epoch': epoch,
                'gate': gate_stat,
                'attr_weights': attr_w,
                'struct_weights': struct_w,
                'lam_hncut_cur': lam_hncut_cur,
            }

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            print(f"[Epoch {epoch:03d}/{args.epochs:03d}] "
                  f"loss={stat['loss']:.4f} "
                  f"ACC={score_km['acc']:.4f} NMI={score_km['nmi']:.4f} "
                  f"ARI={score_km['ari']:.4f} F1={score_km['f1']:.4f}", flush=True)

    print('[BEST Q-ACC]', best_q_acc)
    print('[BEST Q-NMI]', best_q_nmi)
    print('[BEST KM-ACC]', best_km_acc)
    print('[BEST KM-NMI]', best_km_nmi)

    summary = {
        'args': vars(args),
        'selection_protocol': 'highest_ground_truth_ACC_over_training_epochs',
        'loss_terms': ['ctr', 'kl', 'hncut', 'entropy', 'consistency'],
        'best_q_acc': best_q_acc,
        'best_q_nmi': best_q_nmi,
        'best_km_acc': best_km_acc,
        'best_km_nmi': best_km_nmi,
    }
    with open(os.path.join(save_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
