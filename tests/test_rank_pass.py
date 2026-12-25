import unittest
from unittest.mock import patch
from test_factored_rank import decoder, mx


@unittest.skipIf(mx is None, "requires MLX")
class RankPass(unittest.TestCase):
    def test_one_reference_per_row_and_one_call_per_group(self):
        from slie_cpp.internal_debug import rank
        from slie_cpp.factored_rank import partitions
        for arch in ("qwen2", "llama"):
            net = decoder(arch)
            rows = [dict(x=[1,2],target=3,repair=True),
                    dict(x=[4,5],target=2,repair=False,guard="profile")]
            groups = partitions(net.candidates,4,160)
            with patch.object(net,"logits",wraps=net.logits) as forward:
                rank(net,rows,budget=3,factor_bytes=160)
            self.assertEqual(forward.call_count,2*(1+len(groups)))

    def test_nonwinning_logit_drift_rejected(self):
        from slie_cpp.gradient_geometry import margin_factors, logit_signature
        net = decoder("qwen2")
        row = dict(x=[2,3],target=1,repair=True)
        logits = net.logits({},row["x"])
        worst = int(mx.argmin(logits).item())
        changed = logits - (mx.arange(logits.size)==worst).astype(mx.float32)
        self.assertEqual(mx.argmax(logits).item(),mx.argmax(changed).item())
        with self.assertRaisesRegex(ArithmeticError,"changed logits"):
            margin_factors(net,row,reference=logit_signature(changed,logits.size))
        for invalid in (mx.array([float("nan")]), mx.array([[1.0]])):
            with self.assertRaises(ArithmeticError):
                logit_signature(invalid,1)
