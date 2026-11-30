import unittest

import numpy as np

from pipeline.flow_retrieval import BruteForce, InvertedIndex
from pipeline.mst_color_retrieval import MSTColorIndex, ReconstructionWork


class MSTColorTest(unittest.TestCase):
    def compare(self, ref, queries, counts):
        expected=BruteForce(ref,counts).score(queries)
        color=InvertedIndex(ref,counts,colors=True)
        mst=MSTColorIndex(ref,counts)
        for i in range(len(mst.parents)):
            a,b=color.offsets[i:i+2]
            np.testing.assert_array_equal(mst.reconstruct(i)[0],color.values[a:b])
        for index in (InvertedIndex(ref,counts),color,mst):
            np.testing.assert_array_equal(index.score(queries),expected)
        return mst

    def test_missing_unseen_repeated_classes_and_empty(self):
        ref=np.array([[0,-1,0],[0,1,1],[-1,-1,-1],[-1,0,-1]],np.int16)
        q=np.array([[0,1,2],[-1,0,-1],[-1,1,-1],[2,-1,-1],[-1,-1,-1],[91000,-1,-1]])
        mst=self.compare(ref,q,[3,2,3]); work=ReconstructionWork(); mst.score(q,work)
        self.assertGreater(work.lists,0)
        self.compare(ref[:0],q,[3,2,3])

    def test_random_reference_and_root(self):
        rng=np.random.default_rng(7)
        ref=rng.integers(0,4,(73,11),dtype=np.int16)
        ref[rng.random(ref.shape)<.1]=-1
        ref[:,1]=ref[:,0]
        q=rng.integers(-1,5,(25,11),dtype=np.int16)
        self.compare(ref,q,[4]*11)


if __name__=='__main__': unittest.main()
