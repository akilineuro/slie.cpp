"""Host-assisted search over one local edit of a restricted list expression.

All inputs and candidates pass through the non-executing slice interpreter.
The caller owns the specification and must independently validate any output.
"""
import ast
from dataclasses import dataclass

from .slice_checks import parse,verify
from .slice_feedback import failures


@dataclass(frozen=True)
class Search:
    line: bytes | None
    tried: int
    screened: int
    examples: int
    exhausted: bool


def edits(left,right,raw):
    """Enumerate syntax-local substitutions without task labels or target code."""
    parse(left,right,raw)
    text=raw.partition(b"\n")[0].strip().decode("ascii")
    root=ast.parse(text,mode="eval").body
    indices=("",right,"-"+right,f"len({left})-{right}",right+"+1",right+"-1","1","2")
    strides=("","-1","2","-2","3","-3","4","-4")
    def fragment(node):
        return "" if node is None else text[node.col_offset:node.end_col_offset]
    def replace(node,value):
        return (" "+text[:node.col_offset]+value+text[node.end_col_offset:]+"\n").encode("ascii")
    for node in ast.walk(root):
        if isinstance(node,ast.Slice):
            fields=list(map(fragment,(node.lower,node.upper,node.step)))
            for i,options in enumerate((indices,indices,strides)):
                for option in options:
                    if option!=fields[i]:
                        parts=fields.copy()
                        parts[i]=option
                        yield replace(node,":".join(parts if parts[2] else parts[:2]))
        elif isinstance(node,ast.Subscript):
            yield replace(node,fragment(node.value))
            yield replace(node,fragment(node)+"[::-1]")
        elif isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):
            # The same operator also occurs in index arithmetic. The original
            # grammar and candidate parser enforce operand types and bounds.
            a,b=map(fragment,(node.left,node.right))
            yield replace(node,a)
            yield replace(node,b)
            yield replace(node,b+" + "+a)
    for addition in (left,f"{left}[:{right}]",f"{left}[{right}:]"):
        yield replace(root,text+" + "+addition)
        yield replace(root,addition+" + "+text)


def repair(left,right,raw,oracle,*,budget=256):
    """Return one candidate passing through length 32, or abstain.

    Start with concrete failure inputs. Add the first counterexample from
    every full check to reject future candidates cheaply. No model calls.
    """
    if type(budget) is not int or not 1<=budget<=256:
        raise ValueError("expected an edit budget from 1 through 256")
    cases=failures(left,right,raw,oracle)
    if not cases:
        return Search(None,0,0,0,False)
    tests={(c.length,c.count):c.expected for c in cases}
    seen={raw.partition(b"\n")[0]+b"\n"}
    tried=screened=0
    for line in edits(left,right,raw):
        if line in seen:
            continue
        if tried>=budget:
            return Search(None,tried,screened,len(tests),True)
        seen.add(line)
        tried+=1
        try:
            operation=parse(left,right,line)
            if any(operation(n,k)!=expected for (n,k),expected in tests.items()):
                continue
        except (ValueError,ZeroDivisionError):
            continue
        screened+=1
        verdict=verify(left,right,line,oracle)
        if verdict.status=="pass":
            return Search(line,tried,screened,len(tests),False)
        if verdict.status=="wrong":
            n,k,expected,_=verdict.witness
            tests[n,k]=expected
    return Search(None,tried,screened,len(tests),False)
