import unittest
from unittest.mock import patch

from experiments.token_traces import audit,validate,vocabulary


class TokenTraceTests(unittest.TestCase):
    pieces={1:(False,b" x"),2:(False,b"\n\n"),3:(True,b"<end>"),4:(False,b" y")}

    def test_stop_and_length(self):
        row=dict(tokens=2,line=" x",ended=True)
        for event in ([2,"0a0a",None],[3,"","stop"]):
            validate(row,[[1,"2078",None],event],self.pieces,3)
        validate(dict(tokens=1,line=" x",ended=False),[[1,"2078","length"]],self.pieces,1)
        validate(row,[[1,"2078",None],[3,"","stop"]],self.pieces,2)

    def test_text_alone_cannot_prove_tokens(self):
        row=dict(tokens=2,line=" x",ended=True)
        for events in ([[4,"2078",None],[2,"0a0a",None]],
                       [[1,"2078",None],[4,"","stop"]],
                       [[1,"2078",None],[2,"0a0a","length"]],
                       [[1,"2078",None],[3,"3c656e643e","stop"]]):
            with self.assertRaises(ValueError):
                validate(row,events,self.pieces,3)
        with self.assertRaisesRegex(ValueError,"truncated"):
            validate(dict(tokens=1,line=" x",ended=False),[[1,"2078",None]],self.pieces,3)

    @patch("experiments.token_traces.subprocess.check_output")
    def test_lookup_and_coverage(self,output):
        output.return_value="1\t0\t2078\n3\t1\t3c656e643e\n"
        entry=dict(rows={"x":dict(tokens=2,line=" x",ended=True)},
                   traces={"x":[[1,"2078",None],[3,"","stop"]]})
        self.assertEqual(audit("cli","model",{"a":{"g":entry}},3),1)
        with self.assertRaises(ValueError):
            vocabulary("cli","model",[1])
        for text in ("1\t0\t2078\n","1\t0\t2078\n2\t1\t3c656e643e\n"):
            output.return_value=text
            with self.assertRaises(ValueError):
                vocabulary("cli","model",[1,3])
        entry["traces"].clear()
        with self.assertRaises(ValueError):
            audit("cli","model",{"a":{"g":entry}},3)
