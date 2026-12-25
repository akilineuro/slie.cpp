"""Slow readers must get complete training payloads and remain interruptible."""
from concurrent.futures import ThreadPoolExecutor
from repair_fixture import TokenFixture
import hashlib
from pathlib import Path
import sys
import tempfile
import time
import unittest

from slie_cpp.deployment import Deployment,Repair


class TrainerTransfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root/"adapter"
        self.ready = self.root/"ready"
        self.script = self.root/"reader.py"
        self.record = Repair("test",1e10,32767,(123456789,)*32768,True,True,True,True)

    def start(self,delay,deadline):
        self.script.write_text(f"""
import sys, time, hashlib
from pathlib import Path
Path(__file__).with_name('ready').touch()
time.sleep({delay})
payload = sys.stdin.buffer.read()
Path(sys.argv[1]).write_bytes(payload)
print('parent_id', '0'*64, sep=chr(9))
print('adapter_id', hashlib.sha256(payload).hexdigest(), sep=chr(9))
""")
        self.d = Deployment(TokenFixture(),"test",mode="manual",training_deadline=deadline)
        self.key = self.d.collect(self.record)

    def fit(self):
        return self.d.fit(sys.executable,self.script,self.output,[self.key],requested=True)

    def test_delayed_reader(self):
        self.start(.35,5)
        expected = ("32767"+" 123456789"*32768+"\n").encode()
        candidate = self.fit()
        self.assertEqual(self.output.read_bytes(),expected)
        self.assertEqual(candidate.digest,hashlib.sha256(expected).hexdigest())
        self.assertFalse(self.d._training)

    def test_deadline_during_write(self):
        self.start(10,.25)
        with self.assertRaises(TimeoutError):
            self.fit()
        self.assertFalse(self.output.exists() or self.d._training)

    def test_disable_during_write(self):
        self.start(10,5)
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.fit)
            deadline = time.monotonic()+3
            while not self.ready.exists() and not job.done() and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertTrue(self.ready.exists())
            self.d.configure("off")
            with self.assertRaises(PermissionError):
                job.result(timeout=2)
        self.assertFalse(self.output.exists() or self.d._training)
