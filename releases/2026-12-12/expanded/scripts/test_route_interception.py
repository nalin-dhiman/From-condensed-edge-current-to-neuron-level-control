import unittest
import numpy as np
from scipy import sparse
from route_interception import transition, backward, endpoint_probabilities, sample_successful


class RouteTests(unittest.TestCase):
    def test_integer_synapse_weights(self):
        p=transition(sparse.csr_matrix(np.array([[0,2,1],[0,0,0],[0,0,0]],dtype=np.uint64)))
        np.testing.assert_allclose(p.toarray()[0],[0,2/3,1/3])

    def test_budget_deficit_not_redistributed(self):
        w=sparse.csr_matrix([[0.,1,1],[0,0,0],[0,0,0]])
        p=transition(w,[10,0,0]);mu=np.array([1.,0,0])
        self.assertAlmostEqual(endpoint_probabilities(p,[1],mu,3).sum(),.1)

    def test_first_hit_and_endpoint_competition(self):
        p=sparse.csr_matrix([[0.,.3,.7],[0,0,1],[0,1,0]])
        mu=np.array([1.,0,0]);q=endpoint_probabilities(p,[1,2],mu,5)
        np.testing.assert_allclose(q,[.3,.7])
        self.assertAlmostEqual(mu @ backward(p,[1,2],5)[-1],1.)

    def test_distinct_visit_recurrence_not_traversal_count(self):
        p=sparse.csr_matrix([[.5,.5,0],[0,0,1],[0,0,0]])
        mu=np.array([1.,0,0]);s,(count,_,ep,lens)=sample_successful(p,[2],mu,7,20000,27)
        self.assertAlmostEqual(s,1-.5**6)
        self.assertEqual(count[0],20000);self.assertEqual(count[1],20000)
        self.assertEqual(count[2],0);self.assertEqual(ep[2],20000)
        self.assertGreater(np.dot(lens,np.arange(8))/20000,2.)

    def test_conditioning_on_rare_success_and_exact_block(self):
        # Only 0.0011 of baseline paths succeed. Conditional visit probability
        # of node 1 is 10/11, known independently of the sampler.
        p=sparse.csr_matrix([[0,.001,.0001,0],[0,0,0,1],[0,0,0,1],[0,0,0,0]])
        mu=np.array([1.,0,0,0]);s,(c,_,_,_)=sample_successful(p,[3],mu,2,40000,53)
        self.assertAlmostEqual(s,.0011)
        after=endpoint_probabilities(p,[3],mu,2,blocked=[1]).sum()
        self.assertAlmostEqual((s-after)/s,10/11)
        self.assertLess(abs(c[1]/40000-10/11),.007)
        self.assertAlmostEqual(endpoint_probabilities(p,[3],mu,1).sum(),0.)

    def test_uniform_non_target_source_conversion(self):
        p=sparse.csr_matrix([[0.,1],[0,0]])
        self.assertAlmostEqual(endpoint_probabilities(p,[1],np.array([1.,0]),1).sum(),1.)
        self.assertAlmostEqual(endpoint_probabilities(p,[1],np.array([.5,.5]),1).sum(),1.)
        self.assertAlmostEqual(endpoint_probabilities(p,[1],np.array([.5,.5]),1,blocked=[0]).sum(),.5)

    def test_union_not_sum(self):
        p=sparse.csr_matrix([[0.,1,0,0],[0,0,1,0],[0,0,0,1],[0,0,0,0]])
        mu=np.array([1.,0,0,0]);base=endpoint_probabilities(p,[3],mu,3).sum()
        union=base-endpoint_probabilities(p,[3],mu,3,blocked=[1,2]).sum()
        self.assertEqual(union,1.)


if __name__=='__main__':unittest.main()
