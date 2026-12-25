"""Opt-in bounded semantics for one indexed list comprehension. No execution."""
import ast
import keyword
import re

from .slice_checks import Verdict


def parse(left,right,raw):
    """Accept [xs[i] for i in range(...) if ...] over anonymous positions."""
    def identifier(name):
        return (type(name) is str and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}",name)
                and not keyword.iskeyword(name) and name not in ("len","range","__debug__"))

    if not identifier(left) or not identifier(right) or left==right:
        raise ValueError("invalid parameters")
    if (type(raw) is not bytes or not 2<=len(raw)<=193 or not raw.startswith(b" ")
            or not raw.endswith(b"\n") or not re.fullmatch(rb"[ a-zA-Z_0-9(),%<\[\]=]+",raw[:-1])):
        raise ValueError("expected one complete expression")
    try:
        root = ast.parse(raw.strip().decode("ascii"),mode="eval").body
    except (SyntaxError,RecursionError) as exc:
        raise ValueError("invalid syntax") from exc
    if not isinstance(root,ast.ListComp) or len(root.generators)!=1:
        raise ValueError("expected one comprehension")
    (loop,) = root.generators
    if (loop.is_async or not isinstance(loop.target,ast.Name) or not identifier(loop.target.id)
            or loop.target.id in (left,right) or len(loop.ifs)>1):
        raise ValueError("invalid loop")
    index = loop.target.id

    def named(node,name):
        return isinstance(node,ast.Name) and node.id==name

    def call(node,name):
        return isinstance(node,ast.Call) and named(node.func,name) and not node.keywords

    def length(node):
        return call(node,"len") and len(node.args)==1 and named(node.args[0],left)

    def number(node):
        return isinstance(node,ast.Constant) and type(node.value) is int and 0<=node.value<=64

    def bound(node):
        if number(node):
            return lambda n,k:node.value
        if named(node,right):
            return lambda n,k:k
        if length(node):
            return lambda n,k:n
        raise ValueError("unsupported bound")

    if (not isinstance(root.elt,ast.Subscript) or not named(root.elt.value,left)
            or not named(root.elt.slice,index) or not call(loop.iter,"range")
            or not 1<=len(loop.iter.args)<=3):
        raise ValueError("unsupported iteration")
    args = tuple(map(bound,loop.iter.args))
    divisor = None
    guard_length = False
    if loop.ifs:
        test = loop.ifs[0]
        if not isinstance(test,ast.Compare) or len(test.ops)!=1:
            raise ValueError("unsupported filter")
        a,b = test.left,test.comparators[0]
        if named(a,index) and isinstance(test.ops[0],ast.Lt) and length(b):
            guard_length = True
        elif (isinstance(a,ast.BinOp) and isinstance(a.op,ast.Mod) and named(a.left,index)
              and number(a.right) and isinstance(test.ops[0],ast.Eq) and number(b) and b.value==0):
            divisor = a.right.value
        else:
            raise ValueError("unsupported filter")

    def apply(n,k):
        if type(n) is not int or type(k) is not int or not 0<=k<=n<=64:
            raise ValueError("outside checked domain")
        indices = range(*(f(n,k) for f in args))
        selected = tuple(i for i in indices if (not guard_length or i<n)
                         and (divisor is None or i%divisor==0))
        if any(i>=n for i in selected):
            raise IndexError("outside list")
        return selected
    return apply


def verify(left,right,raw,oracle,*,limit=32):
    if type(limit) is not int or not 1<=limit<=64:
        raise ValueError("invalid domain")
    try:
        apply = parse(left,right,raw)
    except ValueError:
        return Verdict("unsupported")
    for n in range(limit+1):
        for k in range(n+1):
            expected = oracle(n,k)
            if type(expected) is not tuple or any(type(i) is not int or not 0<=i<n for i in expected):
                raise ValueError("invalid expected indices")
            try:
                got = apply(n,k)
            except (IndexError,ValueError,ZeroDivisionError):
                got = None
            if got!=expected:
                return Verdict("wrong",(n,k,expected,got))
    return Verdict("pass")
