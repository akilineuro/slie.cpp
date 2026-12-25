import unittest

from scripts.final_down_trial import TASKS, correct, passes_screen, score


class FinalDownTrial(unittest.TestCase):
    def test_oracle(self):
        for task in TASKS:
            symbol, _, a, b, _ = task
            self.assertTrue(correct(task, f" ({a} {symbol} {b})"))
            self.assertEqual(correct(task, f"{b} {symbol} {a}"), symbol not in ("-", "%"))
            for invalid in ("", "<unfinished>", f"{a} ** {b}", f"{a} ^ unknown",
                            f"({a} ^ {b}).bincount(1)", f"{a} % {a}", "print(1)"):
                self.assertFalse(correct(task, invalid))

    def test_reject_partial_run(self):
        for raw in ("", "PRED 00 00 00\n", "PRED 00 00\n" * len(TASKS)):
            with self.assertRaises(ValueError):
                score(raw)

    def test_transfer_requires_no_regression(self):
        rows = [(task[0], [True, True, True]) for task in TASKS]
        self.assertFalse(passes_screen(rows, 1))
        rows[0][1][0] = False
        self.assertTrue(passes_screen(rows, 1))
        rows[-1][1][1] = False
        self.assertFalse(passes_screen(rows, 1))
        self.assertTrue(passes_screen(rows, 2))
        with self.assertRaises(ValueError):
            passes_screen(rows[:-1], 1)


class BroadReplay(unittest.TestCase):
    def test_separate_prompts(self):
        from scripts.broad_replay import FRESH
        self.assertEqual(len({t[1] for t in TASKS + FRESH}), len(TASKS + FRESH))
        for xor, overlap in zip(FRESH[:6], FRESH[6:12]):
            self.assertEqual((xor[0], overlap[0]), ("^", "&"))
            self.assertEqual(xor[2:4], overlap[2:4])

    def test_reversed_subtraction(self):
        from scripts.broad_replay import FRESH
        self.assertTrue(correct(FRESH[-1], "present - past"))
        self.assertFalse(correct(FRESH[-1], "past - present"))
        with self.assertRaises(ValueError):
            correct((*FRESH[-1][:5], "invalid"), "present - past")

    def test_preserve_prompt_order_on_wire(self):
        from unittest.mock import patch
        from scripts.broad_replay import DEV, FRESH
        from scripts.final_down_trial import collect
        with patch("scripts.final_down_trial.subprocess.run") as run:
            run.return_value.stdout = ""
            collect("test", "model", tasks=DEV + FRESH, mode="--early")
            self.assertEqual(run.call_args.args[0], ["test", "model", "--early"])
            lines = run.call_args.kwargs["input"].splitlines()
            self.assertEqual(len(lines), 2 * (len(DEV) + len(FRESH)))
            self.assertEqual(lines[-2:], ["def net_change(past, present):", "Subtract past from present."])

    def test_combined_screen(self):
        import contextlib
        import io
        from scripts.broad_replay import DEV, FRESH, evaluate
        control = "wide original [ incoming_mask ^ outgoing_mask] control [ incoming_mask & outgoing_mask]"
        rows = []
        for op, _, a, b, _, *order in DEV + FRESH:
            if order:
                a, b = b, a
            answer = f"{a} {op} {b}".encode().hex()
            base = "00" if op == "^" else answer
            rows.append(f"PRED {base} {base} {answer}")
        with contextlib.redirect_stdout(io.StringIO()):
            def check(lines):
                return evaluate("\n".join(lines))
            self.assertTrue(check([control] + rows))
            self.assertFalse(check([control.replace("^", "&")] + rows))
            for i in (1, -1):
                bad = rows.copy()
                bad[i] = bad[i].rsplit(" ", 1)[0] + " 00"
                self.assertFalse(check([control] + bad))
            for incomplete in (rows, [control] + rows[:-1], [control, control] + rows):
                with self.assertRaises(ValueError):
                    check(incomplete)
