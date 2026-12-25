"""Public constant grouping, consent and independent prompt boundaries."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from repair_fixture import TokenFixture
from slie_cpp.deployment import Deployment
from slie_cpp.fact_learning import approve, withdraw
from slie_cpp.fact_variants import _authorize, _bind, inspect, questions
from slie_cpp.knowledge import Observation

try:
    import numpy as np
except ImportError:
    np = None


class Variants(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(
            patch("slie_cpp.deployment.time.time", return_value=100)
        )
        self.parent = "1" * 64
        self.header = "Context\n"
        self.names = ("FIG", "PEAR", "PLUM")
        self.enterContext(patch("slie_cpp.fact_learning.sha", return_value=self.parent))
        self.enterContext(patch("slie_cpp.fact_variants.sha", return_value=self.parent))
        self.encoder = self.enterContext(patch("slie_cpp.fact_learning._run"))
        self.deployment = Deployment(
            TokenFixture(),
            "demo",
            mode="auto",
            constant_schema={n: ("ledger", "count") for n in self.names},
        )
        self.revisions = {
            name: self.deployment.update_constant(
                name,
                0,
                (Observation("ledger", i, 90, 150), Observation("count", i, 92, 130)),
                approved=True,
                scope="demo",
            )
            for i, name in enumerate(self.names)
        }
        self.reserved = ((900,),)
        self.grants = self.make_grants()

    def make_grants(self, wrong=False):
        grants = []
        for i, (name, prompt) in enumerate(questions(self.names, self.header)):
            revision = self.revisions["PLUM" if wrong and i == 0 else name]
            self.encoder.return_value = (
                f"1 {i + 2}\n1 {i + 2} {100 + revision.value} 200\n".encode()
            )
            grants.append(
                approve(
                    self.deployment,
                    "model",
                    "build",
                    revision,
                    prompt,
                    scope="demo",
                    parent=self.parent,
                    max_tokens=2,
                    public=True,
                    redacted=True,
                    immutable=True,
                    weight_consent=True,
                )
            )
        return tuple(grants)

    def test_cartesian(self):
        roots, n = _bind(self.grants[::-1], self.header, self.reserved)
        self.assertEqual(n, 3)
        self.assertEqual(roots, tuple((1, i + 2) for i in range(12)))
        for g in [self.grants[:-1], self.grants[:-1] + self.grants[:1]]:
            with self.assertRaises(ValueError):
                _bind(g, self.header, self.reserved)
        for reserved in [((1, 2),), ((1, 3, 4),), ((1,), (1, 0))]:
            with self.assertRaises(PermissionError):
                _bind(self.grants, self.header, reserved)

    def test_wrong_role_even_with_authority(self):
        for grant in self.grants:
            withdraw(self.deployment, grant)
        grants = self.make_grants(wrong=True)
        _authorize(self.deployment, grants, "demo", self.parent)
        with self.assertRaises(PermissionError):
            _bind(grants, self.header, self.reserved)

    def test_replaced_fact_invalidates_all_its_variants(self):
        self.deployment.update_constant(
            "FIG",
            1,
            (Observation("ledger", 4, 96, 150), Observation("count", 4, 98, 130)),
            scope="demo",
            approved=True,
        )
        with self.assertRaises(PermissionError):
            _authorize(self.deployment, self.grants, "demo", self.parent)

    def test_expiry_scope_and_parent(self):
        for scope, parent in [("other", self.parent), ("demo", "other")]:
            with self.assertRaises(PermissionError):
                _authorize(self.deployment, self.grants, scope, parent)
        self.clock.return_value = 130
        with self.assertRaises(PermissionError):
            _authorize(self.deployment, self.grants, "demo", self.parent)

    @unittest.skipIf(np is None, "requires NumPy")
    def test_capacity_and_mid_capture_revocation(self):
        engine = self.enterContext(patch("slie_cpp.Engine"))
        engine.return_value.__enter__.return_value.model_layout.return_value = (
            SimpleNamespace(
                tensors={"key": SimpleNamespace(shape=(8, 8))},
                computation_graph=lambda: SimpleNamespace(candidates={"key": "attn"}),
            )
        )
        calls = []

        def capture(model, key, rows, last):
            calls.append(len(rows))
            if len(calls) == 2:
                withdraw(self.deployment, self.grants[0])
            return np.ones((len(rows), 8))

        def run(budget, controls=((500,),)):
            return inspect(
                self.deployment,
                Path("model"),
                self.grants,
                scope="demo",
                parent=self.parent,
                header=self.header,
                reserved=self.reserved,
                guard_ids=controls,
                key="key",
                budget=budget,
                capture=capture,
            )

        with self.assertRaises(ValueError):
            run(95)
        with self.assertRaises(PermissionError):
            run(96, self.reserved)
        self.assertEqual(calls, [])
        with self.assertRaises(PermissionError):
            run(96)
        self.assertEqual(calls, [1, 3])
