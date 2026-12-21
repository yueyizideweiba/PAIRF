import unittest
import numpy as np
from types import SimpleNamespace
import shapely as sh
from recheck import gate
class DomainTest(unittest.TestCase):
    def setUp(self):
        self.space=sh.difference(sh.box(-5,-5,5,5),sh.box(1,-1,2,1))
        self.p=np.array([.7,.2,.1])
        self.xy=np.array([[[3.,0.],[4.,0.]],[[0.,2.],[3.,2.]]])
        self.o=SimpleNamespace(cls='car',velocity=(1.,0.),position=(0.,0.))
    def test_segment_and_miss(self):
        q,ok=gate(self.space,self.o,self.xy,self.p)
        np.testing.assert_equal(ok,[False,True])
        np.testing.assert_allclose(q,[0,.9,.1])
        np.testing.assert_equal(self.p,[.7,.2,.1])
    def test_inapplicable(self):
        for c in ('pedestrian','bicycle','motorcycle',None):
            self.o.cls=c
            q,ok=gate(self.space,self.o,self.xy,self.p)
            self.assertIsNone(ok)
            np.testing.assert_equal(q,self.p)
    def test_no_candidate(self):
        q,ok=gate(self.space,self.o,self.xy[[0,0]],self.p[:-1])
        self.assertFalse(ok.any())
        np.testing.assert_equal(q,self.p[:-1])
    def test_stationary(self):
        self.o.velocity=(.5,0.)
        self.assertIsNone(gate(self.space,self.o,self.xy,self.p)[1])
if __name__=='__main__': unittest.main()
