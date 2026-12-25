"""Margin estimates must preserve competition with edited and fixed rows."""
import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is optional")

from slie_cpp.row_learning import decode, quantize
from slie_cpp.row_margins import activation_q8, margins, project


class MarginTests(unittest.TestCase):
    def test_projection_agrees_with_full_matrix_for_multiple_chunks(self):
        rng = np.random.default_rng(5)
        activations = rng.standard_normal((9,64))
        selected = [0,1,4,5,9]
        before = quantize(rng.standard_normal((10,64)))
        after = before.copy()
        after[selected] = quantize(rng.standard_normal((5,64)))
        for chunk in (1,2,7,20):
            x, ids, fixed = project(activations,before,selected,chunk)
            original = x @ decode(before).T
            edited = x @ decode(after).T
            prior, proposed, start, end = margins(ids,fixed,selected,
                                                 original[:,selected],edited[:,selected])
            np.testing.assert_array_equal(prior,original.argmax(axis=1))
            np.testing.assert_array_equal(proposed,edited.argmax(axis=1))
            self.assertTrue((start>=0).all())
            np.testing.assert_array_equal(end<0, prior!=proposed)

    def test_ties_with_unchanged_and_movable_rows(self):
        before = [[1,2],[7,1],[1,3],[4,1]]
        after = [[2,2],[3,2],[1,1],[1,6]]
        old,new,start,end = margins([1,1,2,2],[2,3,2,2],[0,3],before,after)
        self.assertEqual(old.tolist(),[1,0,3,0])
        self.assertEqual(new.tolist(),[0,0,2,3])
        self.assertEqual(end.tolist(),[0,0,-1,-5])

    def test_zero_input_and_signed_blocks(self):
        x = np.zeros((1,64))
        x[0,32:34] = (-127,1)
        np.testing.assert_array_equal(activation_q8(x),x)

    def test_invalid_geometry_and_numerics(self):
        for x in (np.zeros((1,31)),np.zeros((0,32)),np.full((1,32),np.nan)):
            with self.assertRaises(ValueError):
                activation_q8(x)
        for selected in ([0,0],[2],[-1],[1,0],[]):
            with self.assertRaises(ValueError):
                project(np.ones((1,32)),quantize(np.ones((2,32))),selected)
        for fixed in ([np.inf],[np.nan],[1,2]):
            with self.assertRaises(ValueError):
                margins([1],fixed,[0],[[1]],[[0]])
        with self.assertRaises(ValueError):
            margins([1],[2],[1],[[1]],[[0]])

    def test_pre_export_compares_stored_rows_to_protected_targets(self):
        from slie_cpp.row_margins import check_guards
        features = np.ones((1,32))
        parent = quantize(np.array([[1.]*32,[0.]*32]))
        self.assertGreater(check_guards(features,parent,[1],parent[[1]],[0]),0)
        with self.assertRaisesRegex(ArithmeticError,"winner change"):
            check_guards(features,parent,[1],quantize(features*2),[0])
        with self.assertRaisesRegex(ArithmeticError,"parent prediction"):
            check_guards(features,parent,[1],parent[[1]],[1])
        with self.assertRaises(ValueError):
            check_guards(features,parent,[1],parent[[1]],[])

    def test_real_writer_stops_before_opening_candidate(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from slie_cpp.row_learning import fit

        with TemporaryDirectory() as tmp:
            model = Path(tmp)/"parent.gguf"
            dest = Path(tmp)/"child.gguf"
            parent = quantize(np.array([[1.]*32,[0.]*32]))
            model.write_bytes(parent.tobytes())
            head = SimpleNamespace(shape=(32,2),dtype="Q8_0",offset=0,bytes=parent.nbytes)
            layout = SimpleNamespace(output_tensor="out",tensors={"out":head},tied_output=False,
                                     hidden=32,vocab=2)
            with patch("slie_cpp.Engine") as engine, patch("slie_cpp.row_learning.trace",
                    return_value=np.ones((2,32))), patch("slie_cpp.row_learning.solve",
                    return_value=([1],np.full((1,32),2.),{})):
                engine.return_value.__enter__.return_value.model_layout.return_value=layout
                with self.assertRaisesRegex(ArithmeticError,"winner change"):
                    fit(model,Path(tmp),[([1],1)],[[2]],dest,guard_targets=[0])
            self.assertFalse(dest.exists())
            self.assertEqual(model.read_bytes(),parent.tobytes())
