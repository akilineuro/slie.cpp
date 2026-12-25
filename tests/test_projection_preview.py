"""Host checks for sparse native scoring and protection decisions."""
import unittest
from unittest.mock import patch

from slie_cpp.projection_preview import encode, evaluate

NAME = "blk.2.attn_q.weight"


class ProjectionPreview(unittest.TestCase):
    def test_sorted_exact_float_bits_and_zero_conversion(self):
        self.assertEqual(encode({NAME:[3,2,1]},[-1,0,2]),
                         f"1\n{NAME} 2\n1 1073741824\n3 3212836864\n")
        self.assertEqual(encode({NAME:[1]},[0]),f"1\n{NAME} 0\n")
        for mask,deltas in (({},[]),({NAME:[0]},[]),({NAME:[True]},[1]),
                            ({NAME:[0,0]},[1,2]),({NAME:[0]},[float("nan")]),
                            ({"output.weight":[1]},[0])):
            with self.assertRaises(ValueError):
                encode(mask,deltas)

    def test_both_schedules_check_guards_replay_and_repair(self):
        rows = [dict(x=[1],target=1,repair=True),
                dict(x=[2],target=2,repair=False,guard="profile"),
                dict(x=[3],target=3,repair=False)]
        parent = [[(1,0,1.)],[(2,2,.1)],[(3,0,.2)]]
        good = [[(1,1,.1)],*parent[1:]]
        for altered,protected,feasible in ((good,True,True),(parent,True,False),
                ([good[0],[(2,1,.1)],good[2]],False,False),
                ([good[0],[(2,2,.13)],good[2]],False,False),
                ([*good[:2],[(3,3,.1)]],False,False)):
            with patch("slie_cpp.projection_preview.scores",
                       side_effect=[parent,parent,good,parent,parent,altered]) as scorer:
                report = evaluate("model",rows,"build",{NAME:[1]},[1])
            self.assertEqual(report["protected"],protected)
            self.assertEqual(report["feasible"],feasible)
            self.assertEqual([c.kwargs["serial"] for c in scorer.call_args_list],
                             [False,False,False,True,True,True])
            self.assertEqual(["preview" in c.kwargs for c in scorer.call_args_list],
                             [False,True,True,False,True,True])

    def test_response_replay_includes_stop_for_each_context(self):
        rows = [
            dict(x=[1],target=3,repair=True,response_length=2),
            dict(x=[1,3],target=4,repair=False,guard="confidence"),
            dict(x=[9,1],target=3,repair=True,response_length=2),
            dict(x=[9,1,3],target=4,repair=False,guard="confidence"),
        ]
        base = [[(3,0,1.)],[(4,4,.1)]]*2
        tokens = [[(3,3,.1)],[(4,4,.1)]]*2
        good = [(3,3,.1),(4,4,.1)]
        bad = [(3,3,.1),(4,3,.9)]
        for second in (good,bad):
            with patch("slie_cpp.projection_preview.scores",
                       side_effect=[base+[bad,bad],base+[bad,bad],tokens+[good,good],
                                    base+[bad,bad],base+[bad,bad],tokens+[good,second]]) as scorer:
                result = evaluate("parent",rows,"build",{NAME:[0]},[1])
            self.assertEqual(scorer.call_args_list[-1].args[1][-2:], [([1],[3,4]),([9,1],[3,4])])
            self.assertEqual(result["schedules"]["serial"]["complete"],2 if second==good else 1)
            self.assertTrue(result["protected"])
            self.assertEqual(result["feasible"],second==good)

    def test_partial_or_ambiguous_response_cannot_be_selected(self):
        from slie_cpp.projection_preview import responses
        start = dict(x=[1],target=2,repair=True,response_length=2)
        stop = dict(x=[1,2],target=3,repair=True)
        for rows in ([start], [dict(start,response_length=True),stop],
                     [start,dict(stop,x=[1,3])], [start,dict(stop,response_length=2)],
                     [start,stop,dict(stop,x=[9])]):
            with self.assertRaises(ValueError):
                responses(rows)

    def test_export_rechecks_stop_and_authorization(self):
        from unittest.mock import Mock
        from slie_cpp.projection_preview import verify_export

        rows = [dict(x=[1],target=3,repair=True,response_length=2),
                dict(x=[1,3],target=4,repair=False,guard="confidence")]
        good = [[(3,3,.1),(4,4,.1)]]
        bad = [[(3,3,.1),(4,3,.9)]]
        authorize = Mock()
        with patch("slie_cpp.projection_preview.scores", side_effect=[good,bad]):
            self.assertFalse(verify_export("candidate",rows,"build",authorize))
        self.assertEqual(authorize.call_count,4)
        with patch("slie_cpp.projection_preview.scores",return_value=good) as scorer:
            with self.assertRaises(PermissionError):
                verify_export("candidate",rows,"build",Mock(side_effect=[None,PermissionError]))
            scorer.assert_called_once()

    def test_matched_control_never_earns_credit(self):
        from slie_cpp.step_rejection import summarize
        rows = [dict(x=[1],target=1,repair=True), dict(x=[2],target=2,repair=True),
                dict(x=[3],target=3,repair=False,guard="confidence")]
        base = [[(1,0,1.)],[(2,0,1.)],[(3,3,.1)]]
        good = [[(1,1,.1)],[(2,2,.1)],base[2]]
        control = [good[0], *base[1:]]
        for original,converted,kind in ((base,control,"conversion_matched"),
                                        (control,base,"already_correct")):
            with patch("slie_cpp.projection_preview.scores",
                       side_effect=[base,base,good,original,converted,good]) as scorer:
                report = evaluate("model",rows,"build",{NAME:[3,5]},[1.,0.])
            self.assertEqual(scorer.call_args_list[4].kwargs["preview"], f"1\n{NAME} 0\n")
            self.assertEqual(report["schedules"]["serial"]["attribution"][kind],1)
            self.assertEqual(report["schedules"]["serial"]["repaired"],1)
            self.assertFalse(report["feasible"])
            self.assertTrue(report["protected"])
            if kind=="conversion_matched":
                history = [dict(step=0,eligible=True,loss=2),
                           dict(step=1,eligible=True,loss=1,native_preflight=report)]
                self.assertEqual(summarize(history)["first_failure"],{"native_conversion":1})

    def test_conversion_of_response_vetoes_even_when_single_tokens_pass(self):
        rows = [dict(x=[1],target=3,repair=True,response_length=2),
                dict(x=[1,3],target=4,repair=False,guard="confidence")]
        tokens = [[(3,0,1.)],[(4,4,.1)]]
        good = [(3,3,.1),(4,4,.1)]
        base = tokens + [tokens[0]+tokens[1]]
        converted = tokens + [good]
        trial = [[good[0]],[good[1]],good]
        with patch("slie_cpp.projection_preview.scores",side_effect=[base,converted,trial]*2):
            result = evaluate("parent",rows,"build",{NAME:[0]},[1])
        self.assertFalse(result["feasible"])
        self.assertEqual(result["schedules"]["batch"]["response_attribution"]["conversion_matched"],1)
