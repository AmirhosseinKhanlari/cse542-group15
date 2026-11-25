import unittest

import numpy as np

from experiments.feature_overlap_feasibility import Reservoir, flow_novelty, roles_for


class FeatureOverlapTest(unittest.TestCase):
    def test_exact_overlap_and_missing(self):
        q=np.array([[0,1,2],[0,-1,3],[-1,-1,-1]],np.int16)
        r=np.array([[0,1,2],[0,4,3],[-1,-1,-1]],np.int16)
        out=flow_novelty(q,r,qblock=1,rblock=1)
        np.testing.assert_allclose(out[:2],[0.,0.])
        self.assertTrue(np.isnan(out[2]))
        np.testing.assert_allclose(out,flow_novelty(q,r,20,20),equal_nan=True)

    def test_reference_stratum_disjoint(self):
        class Groups:
            apps={f'ad-{i}':('F',1,1) for i in range(10)} | {f'b-{i}':('Benign',0,1) for i in range(10)} | {'x-unknown':('Selfmite',1,1)}
            def identity(self,c): return c
        roles,types=roles_for(Groups(),Groups.apps,42)
        self.assertEqual(roles['x-unknown'],'unknown')
        self.assertEqual({roles[c] for c in roles if types[c]=='adware'},{'reference','calibration','evaluation'})
        self.assertEqual(roles_for(Groups(),Groups.apps,42),(roles,types))

    def test_reservoir_capacity_and_reproducibility(self):
        a,b=Reservoir(5,1),Reservoir(5,1)
        x=np.arange(100,dtype=np.int16).reshape(50,2)
        for s in (a,b):
            for i in range(0,50,10): s.add(x[i:i+10],np.arange(i,i+10),np.arange(i,i+10))
        self.assertEqual(len(a.keys),5)
        np.testing.assert_array_equal(a.b,b.b)
        np.testing.assert_array_equal(a.ids,b.ids)

    def test_benign_package_across_collections_has_one_role(self):
        class Groups:
            apps={f'06_16_2017-be-2017-p{i}':('Benign',0,1) for i in range(10)}
            apps.update({f'07_01_2017-be-2016-p{i}':('Benign',0,1) for i in range(10)})
            apps.update({f'ad-{i}':('F',1,1) for i in range(10)})
            apps['ad-unknown']=('Selfmite',1,1)
            def identity(self,c): return c.rsplit('-',1)[-1]
        roles,types=roles_for(Groups(),Groups.apps,42)
        self.assertEqual(len(roles),21)
        self.assertEqual(types['06_16_2017-be-2017-p0'],'b17')
        self.assertEqual(types['07_01_2017-be-2016-p0'],'bold')
        self.assertIn(roles['p0'],{'reference','calibration','evaluation'})


if __name__=='__main__': unittest.main()
