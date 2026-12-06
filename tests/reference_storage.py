"""Check exact byte charging, finite-design moments and streamed row formulas."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
import reference_storage_design as design
import reference_stream as stream
from rank_consumer import cached_kld_rows, encode_teacher
from rank_public_transfer import VALID, dense_kls, llama_kls


class TestStorage(unittest.TestCase):
    def test_price_and_allocation(self):
        self.assertEqual((stream.CAP,stream.KS[1]),(127015424,1032))
        cost=design.DENSE+design.INDEX
        self.assertEqual(stream.CAP//cost,127)
        self.assertEqual((stream.CAP-stream.N*design.SPARSE)//cost,64)
        self.assertEqual(design.allocation(127,10),[13]*7+[12]*3)
        self.assertEqual(design.allocation(64,10),[7]*4+[6]*6)

    def test_batched_kernel_agrees_with_single_row(self):
        rng=np.random.Generator(np.random.PCG64(271))
        z,a,b=(rng.standard_normal((2,VALID),dtype=np.float32) for _ in range(3))
        result=stream.score_rows(z,a,b)
        for i in (0,1):
            np.testing.assert_array_equal(dense_kls(z[i],a[i],b[i]),[result[f"dense_{s}"][i] for s in "AB"])
            np.testing.assert_allclose(llama_kls(z[i],a[i],b[i]),[result[f"llama_{s}"][i] for s in "AB"],
                                       rtol=3e-14,atol=1e-15)
            for k in stream.KS:
                ids,head=encode_teacher(z[i],k)
                for s,y in (("A",a),("B",b)):
                    actual=max(0.,float(cached_kld_rows(ids,head,y[i],VALID)))
                    self.assertEqual(actual,result[f"k{k}_{s}"][i])

    def test_analytic_variance_and_global_fallback(self):
        x=np.broadcast_to(np.arange(2048,dtype=float),(10,2048))
        y=np.zeros_like(x)
        population=design.endpoints(x,y)
        rng=np.random.Generator(np.random.PCG64(741))
        with patch.object(design,"SAMPLES",16):
            draws,rmse,counts,_=design.design_draws(population,np.zeros(3),127,1,True,rng)
            var=x[0].var(ddof=1)*sum((1-n/2048)/n/100 for n in counts)
            self.assertAlmostEqual(rmse[2]**2,var,places=9)
            np.testing.assert_array_equal(draws[:,0],draws[:,2])
            baseline=np.array([1.,2.,-1.])
            audit,se,counts,_=design.design_draws(np.zeros_like(population),baseline,8,8,False,rng)
            self.assertEqual(counts,[8])
            self.assertTrue((audit==baseline).all() and (se==0).all())


if __name__=="__main__":
    unittest.main()
