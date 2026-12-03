#!/usr/bin/env python3
"""Construct sparse, high-order relation profiles by restart power iteration."""
from __future__ import annotations

import argparse
import os

from src.data_utils import load_attribute_matrix, load_bipartite_uv, parse_stat_file
from src.relations import (
    DEFAULT_VIEWS,
    build_topk_relation_graph_pi_implicit,
    build_topk_relation_graph_pi_implicit_torch,
    make_incoming_view,
    save_bank,
    torch_cuda_available,
)


def main():
    ap=argparse.ArgumentParser(description='Build high-order relation profiles')
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--bank-dir',default=None)
    ap.add_argument('--topk',type=int,default=128)
    ap.add_argument('--max-iter',type=int,default=100)
    ap.add_argument('--tol',type=float,default=1e-9)
    ap.add_argument('--keep-self',action='store_true')
    ap.add_argument('--backend',choices=('auto','cuda','cpu'),default='auto')
    ap.add_argument('--gpu-batch-size',type=int,default=128)
    ap.add_argument('--gpu-device',default='cuda')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--engine',choices=('thread','process'),default='thread')
    ap.add_argument('--verbose-every',type=int,default=100)
    args=ap.parse_args()
    bank_dir=args.bank_dir or os.path.join(args.data_dir,'relation_bank')
    stats=parse_stat_file(os.path.join(args.data_dir,'stat.txt'))
    b=load_bipartite_uv(os.path.join(args.data_dir,'Edge.txt'),stats.num_u,stats.num_v)
    x=load_attribute_matrix(os.path.join(args.data_dir,'Attribute_U.txt'),stats.num_u,stats.num_a)
    use_cuda=(args.backend=='cuda' or (args.backend=='auto' and torch_cuda_available()))
    if use_cuda and not torch_cuda_available():
        raise RuntimeError('CUDA backend requested but no compatible CUDA device is available')
    outputs=[];incoming=[];metadata=[]
    for name,alpha,beta in DEFAULT_VIEWS:
        print(f'[RELATION] {name}: alpha={alpha}, beta={beta}',flush=True)
        common=dict(B=b,X=x,alpha=alpha,beta=beta,topk=args.topk,
                    max_iter=args.max_iter,tol=args.tol,keep_self=args.keep_self,
                    verbose_every=args.verbose_every)
        if use_cuda:
            out=build_topk_relation_graph_pi_implicit_torch(
                **common,batch_size=args.gpu_batch_size,device=args.gpu_device)
        else:
            out=build_topk_relation_graph_pi_implicit(
                **common,workers=args.workers,engine=args.engine)
        outputs.append(out)
        incoming.append(make_incoming_view(out))
        metadata.append({'name':name,'alpha':alpha,'beta':beta})
    save_bank(bank_dir,metadata,outputs,incoming,{
        'num_u':stats.num_u,'num_v':stats.num_v,'num_a':stats.num_a,
        'topk':args.topk,'keep_self':bool(args.keep_self),
        'max_iter':args.max_iter,'tol':args.tol,'solver':'pi',
        'workers':args.workers,'engine':args.engine,
        'backend':args.backend,'gpu_batch_size':args.gpu_batch_size,
        'gpu_device':args.gpu_device,'pi_mode':'implicit',
    })
    print(f'[SAVED] {bank_dir}',flush=True)

if __name__=='__main__':main()
