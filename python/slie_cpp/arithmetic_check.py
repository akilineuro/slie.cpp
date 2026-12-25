"""Bounded verifier for synthetic two-variable quadratic return statements."""
import ast
from itertools import product


def _parse(line, a, b):
    if (type(line) is not bytes or not 1<=len(line)<=256 or not line.isascii()
            or line.count(b"\n")!=1 or not line.endswith(b"\n") or b"\r" in line):
        raise ValueError
    tree = ast.parse("return"+line.decode("ascii"))
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Return):
        raise ValueError
    expr = tree.body[0].value
    if expr is None or len(list(ast.walk(expr)))>48:
        raise ValueError

    def degree(node):
        if isinstance(node,ast.Name) and node.id in (a,b):
            return 1
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<=1000:
            return 0
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            return degree(node.operand)
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult)):
            i,j = degree(node.left),degree(node.right)
            return i+j if isinstance(node.op,ast.Mult) else max(i,j)
        raise ValueError

    if degree(expr)>2:
        raise ValueError
    return expr


def _value(node,env):
    if isinstance(node,ast.Name):
        return env[node.id]
    if isinstance(node,ast.Constant):
        return node.value
    if isinstance(node,ast.UnaryOp):
        v = _value(node.operand,env)
        return -v if isinstance(node.op,ast.USub) else v
    x,y = _value(node.left,env),_value(node.right,env)
    if isinstance(node.op,ast.Add):
        return x+y
    if isinstance(node.op,ast.Sub):
        return x-y
    return x*y


def _terms(node,a):
    if isinstance(node,ast.Name):
        return {(int(node.id==a),int(node.id!=a)):1}
    if isinstance(node,ast.Constant):
        return {(0,0):node.value}
    if isinstance(node,ast.UnaryOp):
        sign = -1 if isinstance(node.op,ast.USub) else 1
        return {key:sign*v for key,v in _terms(node.operand,a).items()}
    left,right = _terms(node.left,a),_terms(node.right,a)
    if isinstance(node.op,ast.Mult):
        result = {}
        for (i,j),x in left.items():
            for (m,n),y in right.items():
                key = (i+m,j+n)
                result[key] = result.get(key,0)+x*y
        return result
    for key,v in right.items():
        left[key] = left.get(key,0)+(-v if isinstance(node.op,ast.Sub) else v)
    return left


def grade(line,op,k,a,b):
    """Two exact checks for this restricted grammar. Never execute model code."""
    if (type(op) is not int or not 0<=op<8 or type(k) is not int or not 1<=k<=9
            or a==b or not all(type(s) is str and s.isascii() and s.isidentifier() for s in (a,b))):
        raise ValueError("task")
    try:
        expr = _parse(line,a,b)
    except (SyntaxError,ValueError):
        return "unsupported"
    expected = ((0,k,k,0),(0,k,-k,0),(0,k,1,0),(0,1,-k,0),
                (k,0,0,1),(-k,0,0,1),(0,0,k,1),(0,-k,0,1))[op]
    terms = _terms(expr,a)
    actual = tuple(terms.get(key,0) for key in ((0,0),(1,0),(0,1),(1,1),(2,0),(0,2)))
    equivalent = actual==(*expected,0,0)
    # Three distinct points per axis determine degree <= 2 on each axis.
    def target(x,y):
        return ((x+y)*k,(x-y)*k,x*k+y,x-y*k,x*y+k,x*y-k,(x+k)*y,(y-k)*x)[op]
    grid = all(_value(expr,{a:x,b:y})==target(x,y) for x,y in product((-3,0,2),repeat=2))
    if equivalent!=grid:
        raise RuntimeError("arithmetic oracle disagreement")
    return "pass" if equivalent else "wrong"
