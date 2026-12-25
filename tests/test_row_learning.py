import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is optional")

from slie_cpp.row_learning import BLOCK,decode,quantize,solve


class RowLearning(unittest.TestCase):
    def test_q8_zero_signed_and_independent_scales(self):
        values = np.zeros((2,64))
        values[0,:32] = np.linspace(-2.,2.,32)
        values[1,32:] = np.linspace(-.1,.1,32)
        encoded = quantize(values)
        self.assertEqual(encoded.nbytes,4*34)
        self.assertEqual(BLOCK.itemsize,34)
        restored = decode(encoded)
        self.assertTrue(np.all(abs(restored-values) <= np.repeat(
            encoded['d'].astype(float),32,axis=1)*.51))
        self.assertTrue(np.array_equal(restored[0,32:],values[0,32:]))
        for bad in (np.ones((1,31)),np.full((1,32),np.nan),np.full((1,32),1e-15)):
            with self.assertRaises(ValueError):
                quantize(bad)

    def test_protects_overlapping_feature_and_covers_untouched_rival(self):
        inputs = np.array([[1.,0.,3.],[0.,1.,4.]])
        guards = np.array([[0.,0.,1.],[0.,0.,2.]])
        scores = np.array([[2.,0.,7.,1.],[2.,4.,1.,6.]])
        chosen,delta,report = solve(inputs,[3,1],scores,guards,2.)
        self.assertEqual(chosen,[1,3])
        self.assertEqual(report["guard_rank"],1)
        np.testing.assert_allclose(guards@delta.T,0.,atol=1e-10)
        scores[:,chosen] += inputs@delta.T
        for row,target in zip(scores,(3,1)):
            self.assertGreaterEqual(row[target]-np.delete(row,target).max(),2.-1e-8)

    def test_no_edit_on_conflict_or_invalid_labels(self):
        for labels in ([0],[2],[True]):
            with self.assertRaises(ValueError):
                solve([[1.,0.]],labels,[[0.,1.]],[[1.,0.]],1.)
        with self.assertRaises(ArithmeticError):
            solve([[0.,1.],[0.,1.]],[1,2],np.zeros((2,3)),[[1.,0.]],1.)


class ContinuationProtection(unittest.TestCase):
    def test_only_witnessed_continuing_prefixes(self):
        from slie_cpp.row_learning import continuation_prefixes
        seq = [([2],[3,4,5,9]),([1],[3,4,5,9])]
        ok = [(t,t,.1) for t in seq[0][1]]
        partial = [*ok[:2],(5,9,2.),ok[-1]]
        self.assertEqual(continuation_prefixes(seq,[partial,ok],(9,)),
                         [[2,3],[1,3],[1,3,4]])
        for bad in ([partial], [ok,ok[:-1]], [ok,[*ok[:3],(1,1,.1)]]):
            with self.assertRaises(ValueError):
                continuation_prefixes(seq,bad,(9,))
        with self.assertRaises(ValueError):
            continuation_prefixes(seq,[ok,ok],(4,9))

    def test_only_stop_row_loses_continuation_direction(self):
        # The same feature must remain available to the nonterminal target.
        features = [[1.,0.,0.],[1.,1.,0.]]
        anchors = [[0.,0.,1.]]
        z = [[0.,1.,0.],[1.,0.,2.]]
        ids,delta,stats = solve(features,[0,1],z,anchors,2.,
                                terminal=(1,),continuing=[[1.,0.,0.]])
        self.assertEqual(ids,[0,1])
        self.assertGreater(delta[0,0],0.)
        self.assertAlmostEqual(delta[1,0],0.)
        self.assertLess(stats["continuation_drift"],1e-9)
        values = np.asarray(z,dtype=float)
        values[:,:2] += np.asarray(features)@delta.T
        for row,t in zip(values,[0,1]):
            self.assertGreaterEqual(row[t]-np.delete(row,t).max(),2.-1e-7)

    def test_reject_unbound_or_infeasible_protection(self):
        for stop,more in (((),[[0.,1.]]),((1,),None),((0,),[[1.,0.]]),
                          ((1,),[[0.,1.]]),((1,),[[np.nan,0.]])):
            with self.assertRaises(ValueError):
                solve([[0.,1.]],[1],[[0.,1.]],[[1.,0.]],3.,
                      terminal=stop,continuing=more)


class ContextProtection(unittest.TestCase):
    def test_separate_spaces_for_terminal_and_content(self):
        x = [[1.,2.,0.],[2.,1.,0.]]
        z = [[0.,1.,2.],[1.,0.,2.]]
        ids,delta,report = solve(x,[0,1],z,[[0.,0.,1.]],2.,
            terminal=(1,),continuing=[[0.,1.,0.]],contexts=[[1.,0.,0.]])
        self.assertEqual(ids,[0,1])
        self.assertAlmostEqual(delta[0,0],0.)
        self.assertAlmostEqual(delta[1,1],0.)
        self.assertLess(report["context_drift"],1e-8)
        result = np.array(z)
        result[:,:2] += np.array(x)@delta.T
        for i,row in enumerate(result):
            self.assertGreaterEqual(row[i]-np.delete(row,i).max(),2.-1e-7)

    def test_conflicting_or_invalid_context(self):
        for guards in ([[1.,0.]],[],[[np.nan,0.]],[[1.]]):
            with self.assertRaises(ValueError):
                solve([[1.,0.]],[0],[[0.,3.]],[[0.,1.]],2.,contexts=guards)

    def test_bound_after_quantization(self):
        from slie_cpp.row_learning import context_bound
        movement = np.array([[.1,0.],[20.,20.]])
        anchors = np.array([[1.,0.]])
        self.assertEqual(context_bound(anchors,movement,[5,6],(6,),.1),.1)
        with self.assertRaises(ArithmeticError):
            context_bound(anchors,movement,[5,6],(6,),.099)
        with self.assertRaises(ValueError):
            context_bound(anchors,movement,[5,6],(6,),float("nan"))
