import unittest

from slie_cpp.secret_exclusion import excluded


class ExclusionTests(unittest.TestCase):
    def test_split(self):
        for text in (
            '"password": "fixture"',
            "API_KEY=fixture",
            "Bearer synthetic-example",
            "-----BEGIN RSA PRIVATE KEY-----",
            "https://test:fixture@example.invalid",
            "sk-synthetic-fixture-0000",
            "access_token: example",
        ):
            for i in range(len(text) + 1):
                self.assertTrue(excluded(text[:i], text[i:].encode()))
        self.assertTrue(excluded("prompt", b"Bearer synthetic-example"))

    def test_controls(self):
        for code in (
            "next_token = tokens.pop()",
            "if password == expected:",
            "return token_count",
            "teach basic arithmetic",
            "import secrets",
            'os.getenv("API_KEY")',
            "https://example.invalid",
        ):
            self.assertFalse(excluded(code), code)
        self.assertTrue(excluded("x", b"\x00"))
        self.assertTrue(excluded("x", b"x" * 65537))
