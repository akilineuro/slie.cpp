import unittest
from types import SimpleNamespace

from slie_cpp.sequence_targets import capacity_status, interiors


class SequenceCapacity(unittest.TestCase):
    def test_real_limits_and_expansion_agree(self):
        # 256 decisions and 65,536 total prefix tokens.
        exact = [(255,2)] * 64 + [(256,2)] * 64
        for shapes, status in (
            (exact, None),
            ([(256,2)] + exact[1:], "prefix_capacity"),
            ([(1,2)] * 127 + [(1,3)], "decision_capacity"),
            ([(1,1),(1,2)], "sequence_mismatch"),
        ):
            self.assertEqual(capacity_status(iter(shapes),3), status)
            records = [SimpleNamespace(first=n,ids=(1,)*(n+k)) for n,k in shapes]
            if status:
                with self.assertRaises(PermissionError):
                    interiors(records,SimpleNamespace(max_tokens=3))
            else:
                self.assertEqual(len(interiors(records,SimpleNamespace(max_tokens=3))),128)

    def test_single_tokens_do_not_use_expansion(self):
        self.assertIsNone(capacity_status([(32767,1)]*3,None))
