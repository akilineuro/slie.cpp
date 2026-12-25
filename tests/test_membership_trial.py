from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.membership_trial import choice, panel, verify, scan, indexed, q, render, CONTEXT


class Membership(unittest.TestCase):
    def test_reviewed_implementations(self):
        self.assertEqual(verify(),1600)
        for fn in (scan,indexed):
            self.assertEqual(fn([1,1,4],[4,2,4,1]),[4,4,1])
        with self.assertRaises(TypeError):
            indexed([[1]],[[1]])

    def test_prompt_controls(self):
        inputs=[render(t,m) for m in CONTEXT for _,t in panel()]
        self.assertEqual(len(set(inputs)),36)
        for _,t in panel():
            self.assertEqual(render(t,"direct"),q.prompt(t))
            for mode in ("lesson","neutral"):
                self.assertEqual(render(t,mode).replace(CONTEXT[mode],""),q.prompt(t))

    def test_allowlist(self):
        tasks=list(panel())
        self.assertEqual(len({q.prompt(t) for _,t in tasks}),12)
        for _,t in tasks:
            name=t[2]
            for answer,expected in ((name,"scan"),(f"set({name})","indexed")):
                self.assertEqual(choice(t,dict(raw=(" "+answer+"\n").encode().hex())),expected)
            for raw in (name,f"{name}()\n",f"set({name}) + 1\n",f"{name} # extra\n","\n"):
                self.assertEqual(choice(t,dict(raw=raw.encode().hex())),"unknown")
