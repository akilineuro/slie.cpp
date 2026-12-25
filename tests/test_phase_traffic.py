import unittest

from experiments.audit_phase_traffic import analyze, PHASES


class PhaseTraffic(unittest.TestCase):
    def setUp(self):
        tick = 1_000_000_000
        self.reference = {"adapter_id":"ab"*32}
        info = {f"phase_{name}_ns":str(int(offset*tick)) for name,offset in
                zip(PHASES,(16.5,17,18,18.25,19.5,20,21,21.5),strict=True)}
        waves = [dict(begin=i*tick, end=(i+1)*tick, elapsed=.8,
                      first=[.1]*24,finish=[.4]*24) for i in range(30)]
        self.data = dict(waves=waves,threads=1,identical=True,peak=24,hits=31*24*64,
                         version="0"*64,remaining=64,start=16*tick+1,stop=22*tick,
                         info=info | self.reference)

    def test_crossing(self):
        result = analyze(self.data,self.reference,1)
        self.assertEqual(result["total"],744)
        self.assertEqual(result["during"],dict(requests=96,first_ms=100,finish_ms=400,requests_s=30))
        self.assertEqual(result["phase_crossing"],48)
        self.assertEqual(result["metal_capture"]["requests"],24)
        self.assertEqual(result["metal_touching"]["requests"],48)
        self.assertEqual(result["phases"]["metal_targets"]["requests"],0)
        self.assertEqual(result["phases"]["optimization"]["requests"],24)
        self.assertEqual(result["phases"]["cpu_capture"]["requests"],24)

    def test_default_pool_counts(self):
        for target,saved,warmed in (("int4",2048,6144),("bf16",0,8192)):
            reference = dict(self.reference,shared_prefix="2049",target_kv=target,
                             metal_int4_rows="32",metal_fp32_rows="60",metal_int8_rows="54")
            info = dict(self.data["info"],**reference,prefix_tokens_saved=str(saved),
                        prefix_tokens_warmed=str(warmed))
            analyze(self.data | {"info":info},reference,1)
            for key in ("prefix_tokens_saved","prefix_tokens_warmed"):
                with self.assertRaises(ValueError):
                    analyze(self.data | {"info":info | {key:"1"}},reference,1)

    def test_corruption(self):
        info = self.data["info"]
        for edit in (dict(threads=4),dict(identical=False),dict(peak=23),dict(hits=0),
                     dict(remaining=128),dict(version="1"*64),dict(start=0),dict(stop=0),
                     dict(info=info | {"phase_setup_ns":"0"}),dict(info=self.reference),
                     dict(info=info | {"phase_metal_targets_ns":"1"}),
                     dict(info=info | {"adapter_id":"00"*32})):
            with self.assertRaises(ValueError):
                analyze(self.data | edit,self.reference,1)
        for edit in (dict(begin=0),dict(end=0),dict(first=[]),dict(finish=[2]*24),
                     dict(elapsed=2),dict(elapsed=float("nan"))):
            rows = list(self.data["waves"])
            rows[18] = rows[18] | edit
            with self.assertRaises(ValueError):
                analyze(self.data | {"waves":rows},self.reference,1)
