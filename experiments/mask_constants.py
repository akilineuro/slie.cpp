"""Exact Python int checks for pointwise bitwise expressions with literals.

The four uniform input pairs (0 or -1 in each operand) cover every combination
at every bit position, including positions above all finite constants.
"""
import ast
import operator
import re

OPS={ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}
TARGET={"&":operator.and_,"|":operator.or_,"^":operator.xor}
PAIRS=((0,0),(0,-1),(-1,0),(-1,-1))


def prove(t,row):
    if not row["ended"]:
        return {"status":"unfinished"}
    text=row["line"]
    if (t.left==t.right or len(text)>256 or
            not re.fullmatch(r"[a-zA-Z0-9_ &|^~()\t-]+",text)):
        return {"status":"unsupported"}

    def interpret(node,inputs):
        if isinstance(node,ast.Name) and node.id in inputs:
            return inputs[node.id]
        if isinstance(node,ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):
            return ~interpret(node.operand,inputs)
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](interpret(node.left,inputs),interpret(node.right,inputs))
        raise ValueError("not bitwise")

    try:
        root=ast.parse(text.strip(" \t"),mode="eval").body
        subtract=isinstance(root,ast.BinOp) and isinstance(root.op,ast.Sub)
        def value(x,y):
            inputs={t.left:x,t.right:y}
            if not subtract:
                return interpret(root,inputs)
            a,b=interpret(root.left,inputs),interpret(root.right,inputs)
            # Without any borrow, integer subtraction is pointwise XOR.
            if b&~a:
                raise ValueError("possible borrow")
            return a-b
        values=[value(x,y) for x,y in PAIRS]
        expected=TARGET[t.target]
        for (x,y),got in zip(PAIRS,values,strict=True):
            diff=got^expected(x,y)
            if diff:
                bit=diff&-diff
                a,b=x&bit,y&bit
                found,wanted=value(a,b),expected(a,b)
                if found==wanted:
                    raise RuntimeError("invalid counterexample")
                return dict(status="wrong",x=a,y=b,got=found,expected=wanted)
        return dict(status="correct")
    except (ValueError,SyntaxError):
        return {"status":"unsupported"}


def probe_failure(t,row):
    """Look for a concrete failure only. Never certify correctness by sampling."""
    if not row["ended"] or len(row["line"])>256 or t.left==t.right:
        return None
    def value(node,x,y):
        if isinstance(node,ast.Name) and node.id in (t.left,t.right):
            return x if node.id==t.left else y
        if isinstance(node,ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):
            return ~value(node.operand,x,y)
        if isinstance(node,ast.BinOp) and type(node.op) in (*OPS,ast.Sub):
            op = operator.sub if isinstance(node.op,ast.Sub) else OPS[type(node.op)]
            return op(value(node.left,x,y),value(node.right,x,y))
        if isinstance(node,ast.Compare) and len(node.ops)==1 and isinstance(node.ops[0],(ast.Eq,ast.NotEq)):
            a,b = value(node.left,x,y),value(node.comparators[0],x,y)
            return a==b if isinstance(node.ops[0],ast.Eq) else a!=b
        raise ValueError("unsupported")
    try:
        expr = ast.parse(row["line"].strip(" \t"),mode="eval").body
        values = [1<<bit for bit in (0,1,8,16,32,64,127)]
        pairs = [(x,y) for v in values for x,y in ((0,v),(v,0),(v,v))]
        pairs.extend((x,y) for v in values for x,y in ((v|3,5),(-1,v)))
        for x,y in pairs:
            got = value(expr,x,y)
            expected = TARGET[t.target](x,y)
            if got!=expected:
                return dict(x=x,y=y,got=got,expected=expected)
    except (SyntaxError,ValueError):
        return None
    return None
