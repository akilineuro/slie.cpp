"""Offline arithmetic examples for a bounded integer grammar. No code execution."""
import ast
import keyword
import re


def parse(left, right, raw):
    """Accept only a complete first line of degree at most four."""
    if (type(raw) is not bytes or len(raw)>4096 or left==right or
            any(type(k) is not str or not k.isascii() or not k.isidentifier()
                or keyword.iskeyword(k) for k in (left,right))):
        raise ValueError("invalid input")
    line,sep,_ = raw.partition(b"\n")
    if not sep or not re.fullmatch(rb"[ a-zA-Z0-9_()+*\t-]{1,128}",line):
        raise ValueError("unsupported line")
    try:
        tree = ast.parse(line.decode("ascii").strip(),mode="eval").body
    except (SyntaxError,RecursionError) as exc:
        raise ValueError("invalid syntax") from exc

    def degree(node):
        if isinstance(node,ast.Name) and node.id in (left,right):
            return 1
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<=10000:
            return 0
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return degree(node.operand)
        if isinstance(node,ast.BinOp):
            a = degree(node.left)
            b = degree(node.right)
            if isinstance(node.op,(ast.Add,ast.Sub)):
                return max(a,b)
            if isinstance(node.op,ast.Mult):
                return a+b
            if (isinstance(node.op,ast.Pow) and isinstance(node.right,ast.Constant)
                    and node.right.value==2 and a>0):
                return 2*a
        raise ValueError("unsupported operation")

    if degree(tree)>4:
        raise ValueError("degree limit")
    return tree


def _value(node,values):
    if isinstance(node,ast.Name):
        return values[node.id]
    if isinstance(node,ast.Constant):
        return node.value
    if isinstance(node,ast.UnaryOp):
        n = _value(node.operand,values)
        return -n if isinstance(node.op,ast.USub) else n
    x,y = _value(node.left,values),_value(node.right,values)
    if isinstance(node.op,ast.Add):
        return x+y
    if isinstance(node.op,ast.Sub):
        return x-y
    if isinstance(node.op,ast.Mult):
        return x*y
    if isinstance(node.op,ast.Pow):
        return x*x
    raise ValueError("unknown operation")


def verdict(left,right,cases,raw):
    """Two trusted examples can refute a formula. A pass is provisional."""
    if (type(cases) not in (tuple,list) or len(cases)!=2 or
            any(type(c) not in (tuple,list) or len(c)!=3 or
                any(type(v) is not int or v.bit_length()>64 for v in c) for c in cases)
            or tuple(cases[0][:2])==tuple(cases[1][:2])):
        return "unknown"
    try:
        tree = parse(left,right,raw)
    except ValueError:
        return "unknown"
    return "pass" if all(_value(tree,{left:x,right:y})==z for x,y,z in cases) else "fail"


def select(left,right,cases,direct,retry):
    if verdict(left,right,cases,direct)=="fail" and verdict(left,right,cases,retry)=="pass":
        return retry
    return direct


def _quadratic_grid(cases):
    """Check a complete equally spaced 5x5 grid and all third differences."""
    if type(cases) not in (tuple,list) or len(cases)!=25:
        return False
    table = {}
    for row in cases:
        if (type(row) not in (tuple,list) or len(row)!=3 or
                any(type(v) is not int or v.bit_length()>64 for v in row)):
            return False
        x,y,z = row
        table[x,y] = z
    xs = sorted({x for x,y in table})
    ys = sorted({y for x,y in table})
    if len(table)!=25 or any(len(axis)!=5 or len({b-a for a,b in zip(axis,axis[1:])})!=1
                            for axis in (xs,ys)):
        return False
    # All pure and mixed third differences must vanish, including xxy and xyy.
    for nx in range(4):
        values = [[table[x,y] for y in ys] for x in xs]
        for _ in range(nx):
            values = [[b-a for a,b in zip(u,v)] for u,v in zip(values,values[1:])]
        for _ in range(3-nx):
            values = [[b-a for a,b in zip(row,row[1:])] for row in values]
        if any(any(row) for row in values):
            return False
    return True


def grid_verdict(left,right,cases,raw):
    """For a trusted quadratic specification, test a whole first-line expression.

    The parser bounds both variable degrees by four. Equality on five distinct
    x values for each y, then five y values, determines equality everywhere.
    Internal consistency cannot authenticate a source or determine user intent.
    """
    if not _quadratic_grid(cases):
        return "unknown"
    try:
        tree = parse(left,right,raw)
    except ValueError:
        return "unknown"
    return "pass" if all(_value(tree,{left:x,right:y})==z for x,y,z in cases) else "fail"


def checked_retry(left,right,cases,direct,retry,*,witnesses=None):
    """Keep direct unless a retry corrects a definite failure on a frozen grid.

    Only the checked first line of a replacement is returned. The original
    response passes through unchanged on abstention and may still be wrong.
    """
    if not _quadratic_grid(cases):
        return direct
    frozen = tuple(tuple(row) for row in cases)
    if witnesses is not None and not corroborated_grid(frozen,witnesses):
        return direct
    if grid_verdict(left,right,frozen,direct)=="fail":
        replacement = retry()
        if grid_verdict(left,right,frozen,replacement)=="pass":
            return replacement.partition(b"\n")[0]+b"\n"
    return direct


def corroborated_grid(cases,witnesses):
    """Compare a quadratic grid with six independently supplied integer observations.

    The witness sites must form a disjoint unit triangle of order two.
    Source identity and independence are the caller's responsibility.
    """
    if not _quadratic_grid(cases) or type(witnesses) not in (tuple,list) or len(witnesses)!=6:
        return False
    values = {}
    for row in witnesses:
        if (type(row) not in (tuple,list) or len(row)!=3 or
                any(type(v) is not int or v.bit_length()>64 for v in row)):
            return False
        x,y,z = row
        values[x,y] = z
    u = min(x for x,y in values)
    v = min(y for x,y in values)
    if set(values)!={(u+i,v+j) for i in range(3) for j in range(3-i)}:
        return False
    # First and second forward differences at the triangle origin.
    c = values[u,v]
    dx,dy = values[u+1,v]-c,values[u,v+1]-c
    xx = values[u+2,v]-2*dx-c
    yy = values[u,v+2]-2*dy-c
    xy = values[u+1,v+1]-dx-dy-c
    for x,y,z in cases:
        i,j = x-u,y-v
        predicted = c+dx*i+dy*j+xx*(i*(i-1)//2)+yy*(j*(j-1)//2)+xy*i*j
        if (x,y) in values or predicted!=z:
            return False
    return True
