"""Independent, non-executing equivalence check for bitwise integer expressions."""
import ast
from dataclasses import dataclass
import operator


@dataclass(frozen=True)
class Verdict:
    status: str
    # Nonnegative operands, required result, observed result.
    witness: tuple[int,int,int,int] | None = None


_BINARY = {ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}


def check(task,raw):
    """Compare a complete first line with the intended per-bit count rule.

    Only pointwise bit operations are allowed. Zero and minus one represent
    all-zero and all-one inputs at every bit position simultaneously. The four
    operand combinations therefore cover every column, even for constants.
    """
    op,_,a,b,*_ = task
    if op not in ("^","&","|") or a==b:
        raise ValueError("expected a binary bitwise task")
    first,sep,_ = raw.partition(b"\n")
    if not sep or len(first)>512:
        return Verdict("unsupported")

    def read(node,x,y,depth=0):
        if depth>12:
            raise ValueError
        if isinstance(node,ast.Name) and node.id in (a,b):
            return x if node.id==a else y
        if isinstance(node,ast.Constant) and type(node.value) is int and node.value.bit_length()<=256:
            return node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):
            return ~read(node.operand,x,y,depth+1)
        if isinstance(node,ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](read(node.left,x,y,depth+1),read(node.right,x,y,depth+1))
        raise ValueError

    try:
        expr = ast.parse(first.decode("ascii").strip(),mode="eval").body
        for left,right in ((0,0),(1,0),(0,1),(1,1)):
            count = left+right
            desired = {"^":count==1,"&":count==2,"|":count>=1}[op]
            actual = read(expr,-left,-right)
            # Locate one differing bit without assuming a machine word width.
            difference = ~actual if desired else actual
            if difference:
                bit = difference & -difference
                x,y = left*bit,right*bit
                expected = bit if desired else 0
                observed = read(expr,x,y)
                if expected==observed:
                    raise RuntimeError("invalid counterexample")
                return Verdict("wrong",(x,y,expected,observed))
    except (SyntaxError,ValueError,RecursionError):
        return Verdict("unsupported")
    return Verdict("equivalent")
