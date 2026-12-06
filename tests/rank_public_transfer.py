"""Small checks on sampling, native row arithmetic and cluster-level standard errors."""
import importlib.util
import csv
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


EXPERIMENTS = Path(__file__).resolve().parents[1]/"experiments"
sys.path.insert(0,str(EXPERIMENTS))
spec = importlib.util.spec_from_file_location("public_transfer_experiment", EXPERIMENTS/"rank_public_transfer.py")
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


def scalar_llama(teacher,candidate):
    f = np.float32
    maximum = max(teacher)
    low = max(min(teacher),maximum-f(16))
    scale = f((maximum-low)/f(65535))
    def normalizer(z):
        return f(math.log(sum(float(f(math.exp(float(v-max(z))))) for v in z)))
    minimum_logp = f(low-maximum-normalizer(teacher))
    other_max = f(max(candidate)+normalizer(candidate))
    result = 0.
    for x,y in zip(teacher,candidate):
        code = round(float(f((x-low)*f(1/scale)))) if scale and x>low else 0
        lp = f(scale*code+minimum_logp)
        if lp > -16:
            result += float(f(f(math.exp(float(lp)))*f(f(lp-y)+other_max)))
    return result


class TestPublicTransfer(unittest.TestCase):
    def test_roster(self):
        roster = list(transfer.blocks())
        self.assertEqual(roster[:2],[(0,0,7,56),(0,0,63,504)])
        self.assertEqual(len(set(roster)),80)
        for c,s,b,j in roster:
            self.assertEqual(j,512*s+8*b)
            self.assertIn(b,range(64))

    def test_native_dense_and_constant_rows(self):
        candidate = np.array([2.,-16.,0.,-32.,4.],np.float32)
        for source in (np.zeros(5,np.float32),np.array([0.2,-15.7,2.1,-70.,-12.4],np.float32)):
            A,B = transfer.llama_kls(source,candidate,source)
            np.testing.assert_allclose([A,B],[scalar_llama(source,candidate),scalar_llama(source,source)],
                                       rtol=2e-6,atol=3e-7)
            positive,zero = transfer.dense_kls(source,candidate,source)
            self.assertGreater(positive,0)
            self.assertEqual(zero,0)

    def test_design_units_are_blocks(self):
        x = np.zeros((10,4,2,8))
        x[:,:,1,:]=2
        info = transfer.design_summary(x)
        self.assertEqual(info["mean"],1.)
        self.assertAlmostEqual(info["se"],math.sqrt((1-2/64)/40))
        self.assertAlmostEqual(info["pooled_within_block_lag1"],1.)

    def test_tied_head_all_allocations(self):
        t = np.array([0.,-2.,-2.,-2.,-6.],dtype=np.float32)
        a = np.array([4.,2.,1.,2.,4.],dtype=np.float32)
        b = np.array([1.,7.,4.,0.,3.],dtype=np.float32)
        ids,head = transfer.encode_teacher(t,2)
        n,k,low,high=transfer.boundary_effect(t-transfer._logsumexp(t),a,b,ids,head)
        self.assertEqual((n,k),(3,1))
        weights=np.exp(head.astype(float))
        tail=max(-np.expm1(float(np.float32(-1e-7))),1-weights.sum())/3
        def gap(i):
            w=np.full(5,tail)
            w[[0,i]]=weights
            return w@(b-a)
        alternatives=[gap(i)-gap(ids[1]) for i in (1,2,3)]
        np.testing.assert_allclose([low,high],[min(alternatives),max(alternatives)],atol=1e-12)

    def test_population_correction_uses_the_same_row(self):
        full=np.broadcast_to(np.arange(2048,dtype=float),(10,2048))
        sample=[]
        for c,s,b,first in transfer.blocks():
            for j in range(first,first+8):
                for vocab in ("valid","full"):
                    for method in ("dense_fp64","llama_uint16","mlx_k512","mlx_k8192","mlx_k32768"):
                        offset=(2 if vocab=="full" else 0)+(0 if method=="dense_fp64" else 1)
                        sample.append(dict(case=c,stratum=s,block=b,position=j,vocab=vocab,method=method,
                                           gap=float(full[c,j])+offset))
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            transfer.population_analysis(sample,dict(A=full,B=np.zeros_like(full)),directory)
            with (directory/"population-estimates.csv").open(newline="") as f:
                rows=list(csv.DictReader(f))
        for row in rows:
            offset=(2 if row["vocab"]=="full" else 0)+(0 if row["method"]=="dense_fp64" else 1)
            self.assertEqual(float(row["adjusted_gap"]),1023.5+offset)
            self.assertEqual(float(row["design_se"]),0.)


if __name__ == "__main__":
    unittest.main()
