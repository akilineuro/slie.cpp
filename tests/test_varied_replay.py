from pathlib import Path
import sys
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"experiments")]
try:
    import varied_transfer as trial
    import adapter_retry
    from precision_bank import tasks
finally:
    sys.path.remove(str(ROOT/"experiments"))


class VariedReplay(TestCase):
    def test_replacement_slots(self):
        fit = trial.fit
        source = list(tasks())
        panels = [source+list(fit.previous.prior.old.held()),source+list(fit.previous.fresh())]
        selected = [[i,"int4"] for i in (3,15,17,39,4,0,28,1,2,5,14,16,26,27,29,41)]
        swaps = fit.replacements(source,selected,panels)
        self.assertEqual(len(set(x[0] for x in swaps)),7)
        for slot,bank,index in swaps:
            self.assertEqual(source[selected[slot][0]][:2],panels[bank][index][:2])
        with self.assertRaises(ValueError):
            fit.replacements(source,selected,[panels[0],source])

    def test_two_styles(self):
        fresh = list(trial.fit.fresh())
        self.assertEqual(len({t[-1] for t in fresh}),64)
        self.assertEqual([t[:4] for t in fresh[:32]],[t[:4] for t in fresh[32:]])

    def test_net_zero_can_hide_loss(self):
        a = trial.compare(["pass","wrong"],["pass","wrong"],["wrong","pass"])
        self.assertEqual(a["varied"]["losses"],[0])
        self.assertEqual(a["varied"]["gains"],[1])
        self.assertEqual(a["paired"]["before"],a["paired"]["after"])
        with self.assertRaises(ValueError):
            trial.compare([],["wrong"],[])

    def test_first_line(self):
        self.assertEqual(adapter_retry.first(b" x[:3]\nextra"),b" x[:3]\n")
        self.assertEqual(adapter_retry.first(b" x["),b" x[")
