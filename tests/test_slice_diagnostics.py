from unittest import TestCase

from slie_cpp.slice_diagnostics import diagnose


class SliceDiagnostics(TestCase):
    def test_equivalent(self):
        for expr in (b" a[len(a)-k::3]\n",b" a[len(a)-k:][::3]\n"):
            self.assertEqual(diagnose("tail",3,"a","k",expr),"pass")

    def test_errors(self):
        for expr,label in [
            (b" a[-k::3]\n","zero_count_only"),
            (b" a[len(a)-k:]\n","missing_stride"),
            (b" a[len(a)-k::5]\n","different_stride"),
            (b" a[k::3]\n","different_range"),
            (b" a[:k]\n","different_range_and_missing_stride"),
            (b" a[::3]\n","other"),
            (b" a[::k]\n","operation_error"),
            (b" a[::0]\n","operation_error"),
            (b" a[:k]\nextra\n","unsupported"),
            (b" a[k:]","unsupported"),
            (b" unknown()\n","unsupported")]:
            with self.subTest(label=label):
                self.assertEqual(diagnose("tail",3,"a","k",expr),label)

    def test_not_just_full_length(self):
        self.assertEqual(diagnose("head",3,"a","k",b" a[::5]\n"),"other")
        self.assertEqual(diagnose("drop",3,"a","k",b" a[k::4]\n"),"different_stride")
        self.assertEqual(diagnose("clip",3,"a","k",b" a[:-k:3]\n"),"zero_count_only")

    def test_invalid(self):
        for mode,step in [("head",True),("other",3),("drop",64),("clip",1)]:
            with self.assertRaises(ValueError):
                diagnose(mode,step,"a","k",b" a[:k]\n")
