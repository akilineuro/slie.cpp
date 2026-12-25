import unittest

from experiments.audit_attention_pair import summarize


def records():
    return [dict(setup_s=i+1,samples=[dict(tokens=[[1,2] for _ in range(24)],
                 submit_s=1,first_s=x,decode_s=2) for x in (1000,1,3)]) for i in range(4)]


class AttentionPair(unittest.TestCase):
    def test_warmup_excluded(self):
        means,elapsed,tokens = summarize(records(),2)
        self.assertEqual(means["old"],dict(setup_s=2.5,first_s=2,decode_s=2))
        self.assertEqual(elapsed,dict(old=5,new=5))
        self.assertEqual(tokens,48)

    def test_incomplete_or_mismatched(self):
        for change in (lambda s: s["tokens"][0].append(3),
                       lambda s: s["tokens"].pop(),
                       lambda s: s.update(first_s=float("nan"))):
            data = records()
            change(data[2]["samples"][0])
            with self.assertRaises(ValueError):
                summarize(data,2)
        with self.assertRaises(ValueError):
            summarize(records(),3)
