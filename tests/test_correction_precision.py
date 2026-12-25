import unittest
from test_factored_rank import decoder, mx


@unittest.skipIf(mx is None, "requires MLX")
class CorrectionPrecision(unittest.TestCase):
    def test_dense_equations_and_directional_derivative(self):
        import numpy as np
        from slie_cpp.correction_precision import reference_logits
        from slie_cpp.internal_debug import log_odds
        for arch in ("llama","qwen2"):
            net = decoder(arch)
            tokens = [5,2,4,3,7]
            with mx.stream(mx.cpu):
                params = {k:v.astype(mx.float64) for k,v in net.candidates.items()}
                z = reference_logits(net,params,tokens)
                self.assertEqual(z.dtype,mx.float64)
                np.testing.assert_allclose(np.asarray(z),np.asarray(net.logits({},tokens)),
                                           rtol=1e-5,atol=2e-6)
                def scalar(w):
                    return log_odds(reference_logits(net,w,tokens), 4)
                grad = mx.grad(scalar)(params)
                rng = np.random.default_rng(711)
                for key,w in params.items():
                    d = mx.array(rng.normal(size=w.shape),dtype=mx.float64)
                    h = 1e-5
                    slope = float(mx.sum(d * grad[key]).item())
                    up = scalar({**params,key:w+h*d})
                    down = scalar({**params,key:w-h*d})
                    self.assertAlmostEqual(slope,float(((up-down)/(2*h)).item()),places=6)

    def test_lost_coordinates_and_zero_perturbation(self):
        import numpy as np
        from slie_cpp.correction_precision import measure
        from slie_cpp.directions import EditSpace
        net = decoder("qwen2")
        space = EditSpace(net,{next(iter(net.candidates)):[0,1]})
        result = measure(space,[1,5,7],1,np.zeros(2),np.ones(2),[1e-14],mx.cpu)
        item, = result["probes"]
        self.assertEqual(item["lost_coordinates"],2)
        self.assertEqual(item["observed"],0)
        self.assertNotEqual(item["forecast"],0)
        self.assertEqual(item["forecast"],-item["terms"]["weight_addition"])
        self.assertTrue(all(v == 0 for k,v in item["terms"].items() if k!="weight_addition"))

    def test_components_have_signed_units(self):
        from slie_cpp.correction_precision import decompose
        result = decompose([2],[1],[3],[5],4,7,6)
        self.assertEqual(result["terms"],dict(weight_addition=-3,gradient=2,curvature=-1,
                                              forward=3,reduction=-1))
        for invalid in ([],[1,2],[float("nan")]):
            with self.assertRaises(ValueError):
                decompose(invalid,[1],[3],[5],4,7,6)
