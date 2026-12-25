import unittest
import mlx.core as mx

from experiments.binding_evidence import binding, energy


class BindingEvidence(unittest.TestCase):
    def test_input_independent_label_shift_cancels(self):
        class Decoder:
            def logits(self, weights, tokens):
                x, y = weights["w"]
                first = x + tokens[0]*y
                return mx.stack([first, x*0])
        rows = [dict(x=[1],target=0,repair=True),dict(x=[-1],target=1,repair=True)]
        for ix in (0,1):
            stats = binding(Decoder(), {"w":mx.zeros(2)}, {"w":[ix]}, rows)["w"]
            self.assertEqual(stats["binding"]["fraction"],ix)
            self.assertEqual(stats["label_preference"]["fraction"],1-ix)

    def test_missing_or_invalid_direction(self):
        self.assertIsNone(energy({"v":[0.,0.]},[1])["v"]["fraction"])
        for ix in ([0,0],[-1],[2],[False]):
            with self.assertRaises(ValueError):
                energy({"v":[1.,0.]},ix)

    def test_orthogonal_projection_uses_the_selected_coordinates_only(self):
        from experiments.binding_evidence import independent_energy
        result = independent_energy([1,2,3],[1,2,0],[0,1])
        self.assertEqual(result, dict(total=9.,kept=0.,fraction=0.))
        result = independent_energy([1,2,3],[0,0,0],[0,2])
        self.assertEqual(result["kept"], 10.)
        self.assertIsNone(independent_energy([1,1],[1,1],[0])["fraction"])
