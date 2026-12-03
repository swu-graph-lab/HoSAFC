"""Standalone functional tests using a small synthetic bipartite graph."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]


def make_example_dataset(root: Path) -> Path:
    d = root / 'Example'
    b = d / 'relation_bank'
    b.mkdir(parents=True)
    n, v, a = 24, 11, 18
    rng = np.random.default_rng(42)
    (d / 'stat.txt').write_text(f'u={n}\tv={v}\tm={2*n}\ta={a}\n')
    (d / 'Edge.txt').write_text(''.join(f'{i} {j}\n' for i in range(n) for j in (i % v, (i+3) % v)))
    (d / 'Attribute_U.txt').write_text(''.join(f'{i}\t{k}\t1\n' for i in range(n) for k in (i % a, (i+5) % a)))
    (d / 'Label_U.txt').write_text(''.join(f'{i}\t{i%3}\n' for i in range(n)))
    from scipy.sparse import diags
    profiles=[]
    for name,alpha,beta in [('ls',.3,.15),('gs',.1,.15),('la',.3,.85),('ga',.1,.85)]:
        rows=np.arange(n)
        out=sp.coo_matrix((np.ones(n),(rows,(rows+3)%n)),shape=(n,n)).tocsr()
        inc=out.T.tocsr()
        sp.save_npz(b/f'{name}_out.npz',out)
        sp.save_npz(b/f'{name}_in.npz',inc)
        profiles.append({'name':name,'alpha':alpha,'beta':beta,
                         'out_file':f'{name}_out.npz','in_file':f'{name}_in.npz'})
    (b / 'meta.json').write_text(json.dumps({'num_u':n,'num_v':v,'num_a':a,
                                            'topk':128,'keep_self':False,'views':profiles}))
    return d


class SmokeTests(unittest.TestCase):
    def test_training_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            sample=make_example_dataset(Path(td))
            output=Path(td)/'results'
            env=os.environ.copy()
            env['OMP_NUM_THREADS']='2'
            env['MKL_NUM_THREADS']='2'
            env['OPENBLAS_NUM_THREADS']='1'
            cmd=[sys.executable,'-u',str(ROOT/'train.py'),
                 '--data-dir',str(sample),'--bank-dir',str(sample/'relation_bank'),
                 '--save-dir',str(output),'--device','cpu','--seed','0',
                 '--epochs','1','--aug-mode','none',
                 '--aug-keep1','1','--aug-keep2','1',
                 '--hidden-dim','32','--emb-dim','16']
            p=subprocess.run(cmd,cwd=ROOT,env=env,text=True,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
            self.assertEqual(p.returncode,0,p.stdout[-2000:])
            self.assertTrue((output/'selected_labels.npy').is_file())
            self.assertTrue((output/'selected_embedding.npy').is_file())
            self.assertEqual(np.load(output/'selected_labels.npy').shape,(24,))
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['best_km_acc']['epoch'],1)
            self.assertEqual(summary['selection_protocol'],'highest_ground_truth_ACC_over_training_epochs')
            self.assertEqual(len(summary['loss_terms']),5)
            for key in ('acc','nmi','ari','f1'):
                self.assertTrue(np.isfinite(float(summary['best_km_acc'][key])))

    def test_bank_constructor(self):
        sys.path.insert(0,str(ROOT))
        from src.relations import build_topk_relation_graph_pi_implicit, make_incoming_view
        B=sp.csr_matrix([[1,0],[1,1],[0,1]],dtype=np.float64)
        X=sp.csr_matrix([[1,0],[0,1],[1,1]],dtype=np.float64)
        out=build_topk_relation_graph_pi_implicit(B,X,.3,.15,2,max_iter=10,workers=1,verbose_every=0)
        inc=make_incoming_view(out)
        self.assertEqual(out.shape,(3,3))
        self.assertEqual(inc.shape,(3,3))
        self.assertTrue(np.allclose(np.asarray(out.sum(axis=1)).ravel(),1.0))


if __name__=='__main__':
    unittest.main()
