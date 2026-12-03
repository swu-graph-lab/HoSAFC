#!/usr/bin/env python3
"""Summarize completed experimental runs without imputing missing seeds."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

DATASETS=('Cora','CiteSeer','MovieLens','Flickr','BlogCatalog')
METRICS=('acc','nmi','ari','f1')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results-root',type=Path,default=Path(__file__).resolve().parent/'results')
    p.add_argument('--out',type=Path,default=Path('metrics_summary.csv'))
    args=p.parse_args()
    rows=[]
    for ds in DATASETS:
        metrics=[];seen=[]
        for path in sorted((args.results_root/ds).glob('seed*/summary.json')):
            j=json.loads(path.read_text())
            v=j.get('best_km_acc')
            if v is None:continue
            seen.append(path.parent.name)
            metrics.append([float(v[k]) for k in METRICS])
        if not metrics:
            print(f'[MISSING] {ds}: no completed runs')
            continue
        arr=np.asarray(metrics)
        row={'dataset':ds,'seeds_completed':len(metrics),'seed_ids':';'.join(seen)}
        for i,k in enumerate(METRICS):
            row[k+'_mean']=float(arr[:,i].mean())
            row[k+'_std']=float(arr[:,i].std(ddof=0))
        rows.append(row)
        print(f'[SUMMARY] {ds}: {len(metrics)}/5 seeds, '+', '.join(f'{k.upper()}={row[k+"_mean"]:.6f}' for k in METRICS))
    if rows:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,list(rows[0].keys()));writer.writeheader();writer.writerows(rows)
        print('[SAVED]',args.out)
if __name__=='__main__':main()
