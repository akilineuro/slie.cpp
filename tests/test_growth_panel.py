import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("aiohttp"), "requires evaluation extras")
class Panel(unittest.TestCase):
    def test_composition_and_scope(self):
        from experiments.growth_panel import design
        from experiments.growth_scope import probes
        panels, controls = design()
        prompts = [p for rows in panels.values() for p,_ in rows] + controls
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertEqual([a[::-1] for _,a in panels["A"]], [a for _,a in panels["combine"]])
        trained = {a for name in ("A","B") for _,a in panels[name]}
        self.assertTrue(trained.isdisjoint(a for _,a in panels["combine"]))
        cases = probes({"panels":panels})
        self.assertEqual(len({p for _,_,p,_ in cases}), 156)
        self.assertTrue(set(prompts).isdisjoint(p for _,_,p,_ in cases))
        self.assertEqual(len({x for _,x,_,_ in cases}),78)
        for reverse, copy in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(reverse[1], copy[1])
            self.assertEqual(reverse[3], copy[3][::-1])
            self.assertNotEqual(reverse[3], copy[3])
