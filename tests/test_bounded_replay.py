from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from audit_bounded_replay import memory, extra, b
from bounded_replay import select, trial


class BoundedReplay(unittest.TestCase):
    def setUp(self):
        self.data={k:[f" {n}\n" for q,n in rows] for k,rows in trial.tasks().items()}
        self.data["second"][0]=" missing\n"

    def test_priority_and_caps(self):
        errors,rows=select(self.data,16)
        self.assertEqual([(x[0],x[1]) for x in errors],[("second",0)])
        self.assertEqual([x[0] for x in rows],["second"]*7+["dev"]*8+["replay"])
        self.assertEqual(len(select(self.data,15)[1]),15)
        self.assertEqual(len(select(self.data,24)[1]),23)
        with self.assertRaises(ValueError):
            select(self.data,14)

    def test_no_duplicate_or_bad_replay(self):
        self.data["replay"][1]=" 0\n"
        self.data["dev"][1]=" 0\n"
        for count in range(14,25):
            errors,rows=select(self.data,count)
            self.assertEqual(len(rows),min(count,21))
            self.assertEqual(len(set(row[2] for row in errors+rows)),len(errors)+len(rows))
            self.assertTrue(all(i!=1 or name=="second" for name,i,*_ in rows))
        self.data["second"][0]=" 926\n"
        with self.assertRaises(ValueError):
            select(self.data,16)

    def test_memory_logs(self):
        text="   123  maximum resident set size\n  43   peak memory footprint\n"
        self.assertEqual(memory(text),[123,43])
        for bad in (text+text, text.replace("123","0"), "", text.replace("43","-5")):
            with self.assertRaises(ValueError):
                memory(bad)

    def test_new_controls(self):
        tasks=list(b.rr.transfer(b.KEYS,b.PAIRS,b.FORMS))
        answers=[f" {n}\n" for q,n in tasks]
        self.assertEqual(sum(extra(tasks,answers)),48)
        answers[5]=" 00\n"
        self.assertEqual(sum(extra(tasks,answers)),47)
        with self.assertRaises(ValueError):
            extra(tasks,answers[:-1])
