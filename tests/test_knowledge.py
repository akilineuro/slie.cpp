import sys
import unittest
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp.deployment import Deployment
from slie_cpp.knowledge import Observation


class Engine:
    def __init__(self):
        self.rows = []

    def shares_model(self, other):
        return True

    def _submit(self, version, text, count):
        self.rows.append((version, text, count))
        return len(self.rows)


class ConstantTests(unittest.TestCase):
    def setUp(self):
        clock = patch("slie_cpp.deployment.time.time", return_value=100.0)
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.schema = {"LIMIT": ("spec", "behavior")}
        self.engines = Engine(), Engine()
        self.d = Deployment(self.engines[0], "team", mode="manual", shared=True,
                            constant_schema=self.schema, replicas=self.engines[1:])
        self.rows = (Observation("spec", 12, 80, 110), Observation("behavior", 12, 90, 130))
        self.options = dict(scope="team", approved=True, shared_consent=True)

    def update(self, expected=0, rows=None, **changes):
        return self.d.update_constant("LIMIT", expected, self.rows if rows is None else rows,
                                      **{**self.options, **changes})

    def read(self, **changes):
        return self.d.submit_with_constant("LIMIT", "x = ", 3, **{"scope": "team", **changes})

    def test_definition_and_schema_copy(self):
        for schema in ({"X": ("s","s")}, {"X": ("a",)}, {"INJECT\n": ("a","b")},
                       {"A": ("a","b\n")}, {str(i): ("a","b") for i in range(129)}):
            with self.assertRaises(ValueError):
                Deployment(Engine(), "team", constant_schema=schema)
        self.schema.clear()
        self.update()
        self.assertEqual(self.read()[1].value, 12)

    def test_approval_and_scope(self):
        for changes in (dict(approved=1), dict(shared_consent=False), dict(scope="other")):
            with self.assertRaises(PermissionError):
                self.update(**changes)
        self.update()
        with self.assertRaises(PermissionError):
            self.read(scope="other")
        with self.assertRaises(PermissionError):
            self.d.revoke_constant("LIMIT", 1, scope="other")
        self.assertEqual(self.read()[1].number, 1)

    def test_configure(self):
        self.update()
        for mode, paused in (("off",False), ("observe",False), ("manual",True)):
            self.d.configure(mode, paused=paused)
            with self.assertRaises(PermissionError):
                self.update(1)
            with self.assertRaises(PermissionError):
                self.read()
        self.d.revoke_constant("LIMIT", 1, scope="team")
        self.d.configure("manual")
        with self.assertRaises(LookupError):
            self.read()

    def test_invalid_evidence_is_atomic(self):
        first = self.update()
        x, y = (replace(row, observed=95) for row in self.rows)
        for bad in ((x,), (x,x), (y,x), (x,replace(y,value=10)), (x,replace(y,expires=100)),
                    (x,replace(y,observed=101)), (x,replace(y,observed=float("nan"))),
                    (x,replace(y,expires=float("inf"))), self.rows, [x,y],
                    (x,replace(y,value=True)), (x,replace(y,source="unknown"))):
            with self.assertRaises(ValueError):
                self.update(1, bad)
            self.assertEqual(self.read()[1], first)
        self.assertFalse(self.d._records)

    def test_no_resurrection(self):
        self.update()
        newer = tuple(replace(row, observed=95, expires=105, value=42) for row in self.rows)
        self.update(1, newer)
        self.now.return_value = 105
        with self.assertRaises(LookupError):
            self.read()
        self.assertFalse(self.d._constants.live)
        for rev in (0,1,2):
            with self.assertRaises(ValueError):
                self.update(rev)
        self.assertEqual(self.d.revoke_constant("LIMIT", 2, scope="team"), 3)
        self.now.return_value = 107
        with self.assertRaises(ValueError):
            self.update(3, tuple(replace(r, observed=104) for r in self.rows))
        self.assertEqual(self.update(3, tuple(replace(r, observed=106) for r in self.rows)).number, 4)

    def test_concurrent_writers(self):
        def write(value):
            try:
                return self.update(rows=tuple(replace(row,value=value) for row in self.rows))
            except ValueError:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            winners = list(filter(None, pool.map(write, range(16))))
        self.assertEqual(winners, [self.read()[1]])

    def test_constant_route_is_explicit_and_does_not_advance_canaries(self):
        self.update()
        self.d._active = ((10, 11), "test-active")
        self.d._trial = ((20, 21), SimpleNamespace(sources=()), SimpleNamespace(expires=500))
        worker = self.d.workers[1]
        self.read(replica=1, base_only=True)
        self.assertEqual(worker.counter, 0)
        self.read(replica=1)
        self.read(replica=1)
        self.assertEqual([v for v, *_ in self.engines[1].rows], [0, 21, 11])
        self.assertEqual(worker.counter, 2)
        with self.assertRaises(ValueError):
            self.read(base_only=1)
        with self.assertRaises(TypeError):
            self.d.submit("x", 2, base_only=True)

    def test_replica_and_plain_request(self):
        self.update()
        self.read(replica=1)
        self.d.submit("x = ", 3)
        self.assertEqual(self.engines[0].rows, [(0,"x = ",3)])
        self.assertEqual(self.engines[1].rows, [(0,"LIMIT = 12\nx = ",3)])
        self.assertNotIn("LIMIT", repr(self.d.audit()))
        for invalid in (-1,2,True):
            with self.assertRaises(ValueError):
                self.read(replica=invalid)

    def pair_store(self):
        self.d = Deployment(self.engines[0], "team", mode="manual", shared=True,
                            constant_schema=dict.fromkeys(("LIMIT", "SIZE"), ("spec", "behavior")),
                            replicas=self.engines[1:])
        return (("LIMIT", 0, self.rows), ("SIZE", 0, tuple(replace(x, value=6) for x in self.rows)))

    def test_atomic_correction_and_order(self):
        pair = self.pair_store()
        before = self.d.update_constants(pair, **self.options)
        a, b = tuple((name, 1, tuple(replace(x, observed=95, value=x.value*2) for x in rows))
                     for name, _, rows in pair)
        for bad in ((a, ("SIZE", 0, b[2])), (a, a), (a, ("SIZE", 1, (b[2][0], self.rows[1]))),
                    (a, ("SIZE", 1, ())), (a, ()), (), [a, b]):
            with self.assertRaises(ValueError):
                self.d.update_constants(bad, **self.options)
            self.assertEqual(self.read()[1], before[0])
        revised = self.d.update_constants((a, b), **self.options)
        _, pinned = self.d.submit_with_constants(("SIZE", "LIMIT"), "code", 4, scope="team",
                                                   replica=1, base_only=True)
        self.assertEqual(pinned, revised[::-1])
        self.assertEqual(self.engines[1].rows, [(0, "SIZE = 12\nLIMIT = 24\ncode", 4)])
        self.assertEqual([row[3] for row in self.d.audit()], ["start", "constant-update", "constant-update"])
        self.assertNotIn("LIMIT", repr(self.d.audit()))

    def test_incomplete_pair_never_admitted(self):
        pair = self.pair_store()
        for denied in (dict(approved=False), dict(scope="other"), dict(shared_consent=1)):
            with self.assertRaises(PermissionError):
                self.d.update_constants(pair, **{**self.options, **denied})
        self.d.update_constants(pair, **self.options)
        with self.assertRaises(ValueError):
            self.d.submit_with_constants(("SIZE", "SIZE"), "code", scope="team")
        self.d.revoke_constant("SIZE", 1, scope="team")
        with self.assertRaises(LookupError):
            self.d.submit_with_constants(("LIMIT", "SIZE"), "code", scope="team")
        self.assertFalse(self.engines[0].rows)
        self.assertEqual(self.read()[1].value, 12)

    def test_concurrent_pair_updates(self):
        pair = self.pair_store()
        self.d.update_constants(pair, **self.options)
        def write(i):
            changes = tuple((name, 1, tuple(replace(x, observed=95, value=i*factor) for x in rows))
                            for (name, _, rows), factor in zip(pair, (2, 1)))
            try:
                return self.d.update_constants(changes, **self.options)
            except ValueError:
                return None
        def read(i):
            _, (a, b) = self.d.submit_with_constants(("LIMIT", "SIZE"), "x", scope="team", replica=i%2)
            self.assertEqual(a.number, b.number)
            self.assertEqual(a.value, 2*b.value)
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = [pool.submit(write if i%4 == 2 else read, i) for i in range(64)]
            winners = list(filter(None, (job.result() for job in jobs)))
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0][0], self.read()[1])
