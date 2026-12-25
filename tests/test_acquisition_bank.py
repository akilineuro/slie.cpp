import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from slie_cpp.acquisition_bank import AcquisitionBank, identity, separate


class Bank(unittest.TestCase):
    def setUp(self):
        self.bank = AcquisitionBank(
            "approved",
            "m",
            1,
            tuple((f"q{i}", f"r{i}", f"a{i}") for i in range(4)),
            time.time() + 60,
            True,
        )

    def test_authority(self):
        self.bank.authorize("approved", "m", 1)
        for change in (
            {"expires": 0},
            {"consent": False},
            {"generation": 2},
            {"scope": "other"},
            {"parent": "changed"},
        ):
            with self.assertRaises(PermissionError):
                replace(self.bank, **change).authorize("approved", "m", 1)

    @patch("slie_cpp.acquisition_bank.subprocess.check_output")
    def test_native_binding_and_separation(self, call):
        call.return_value = "".join(f"{i}\n{i} {100 + i // 4}\n" for i in range(16))
        panels = self.bank.encode(None, Path("."), "header")
        self.assertEqual(
            panels[0]["prompts"], tuple((i,) for i in (0, 4, 1, 5, 2, 6, 3, 7))
        )
        self.assertEqual(panels[1]["answers"], (102, 103))
        self.assertNotEqual(identity(panels), identity(panels[::-1]))
        for other in (((3,),), ((3, 9),)):
            with self.assertRaises(PermissionError):
                separate(panels, other)
        call.return_value = call.return_value.replace("100", "3")
        with self.assertRaises(ValueError):
            self.bank.encode(None, Path("."), "header")
        call.return_value = "1\n2\n" * 16
        with self.assertRaises(ValueError):
            self.bank.encode(None, Path("."), "header")

    @patch("slie_cpp.acquisition_bank.subprocess.check_output")
    def test_excluded_before_tokenization(self, call):
        with self.assertRaises(PermissionError):
            self.bank.encode(None, Path("."), "password=example ")
        call.assert_not_called()

    def test_reserved_sibling_cannot_hide_ancestor(self):
        panels = [{"prompts": [(1, 3)] + [(i,) for i in range(2, 17)]}]
        with self.assertRaises(PermissionError):
            separate(panels, [(1,), (1, 2)])
        separate(panels, [(1, 2), (1, 2, 1)])
