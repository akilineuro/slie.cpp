import json
from pathlib import Path
import tempfile
import unittest

from experiments.compare_prompts import summarize


class PromptAudit(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        for i,name in enumerate(("base1","new1","new2","base2"),1):
            self.root.joinpath(name+".bench").write_text(
                "run,prompt_tokens,decode_tokens,prompt_ms,decode_ms,prompt_tps,decode_tps\n"+
                "".join(f"{r},256,64,{100*i},400,{2560/i},160\n" for r in range(1,6)))
            self.root.joinpath(name+".burst").write_text("".join(
                json.dumps(dict(ticks=[1,2,3,4,5,6+i],first_ms=3,total_ms=6+i,kv="bf16",
                                tokens=[[1,2,3,4]]*24,trial=t))+"\n" for t in range(4)))

    def test_complete(self):
        self.assertEqual(summarize(self.root)["new"]["first_ms"],3)

    def test_warmup_output(self):
        p=self.root/"new2.burst"
        p.write_text(p.read_text().replace("[[1, 2,", "[[1, 5,",1))
        with self.assertRaisesRegex(ValueError,"changed burst"):
            summarize(self.root)

    def test_reused_control(self):
        (self.root/"new2.bench").write_text((self.root/"base1.bench").read_text())
        with self.assertRaisesRegex(ValueError,"duplicate"):
            summarize(self.root)

    def test_corrupt_timing(self):
        p=self.root/"base2.bench"
        p.write_text(p.read_text().replace(",160",",nan"))
        with self.assertRaisesRegex(ValueError,"incorrect throughput"):
            summarize(self.root)
