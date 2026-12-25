"""Bounded, non-executing checks for list slicing expressions."""
import ast
from dataclasses import dataclass
import keyword
import re


@dataclass(frozen=True)
class Verdict:
    status: str
    # Input length, count, expected indices and observed indices (None for an error).
    witness: tuple[int,int,tuple,tuple | None] | None = None


def parse(left,right,raw):
    """Compile a restricted first line into operations on anonymous indices."""
    for name in (left,right):
        if (type(name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}",name)
                or keyword.iskeyword(name) or name in ("len","__debug__")):
            raise ValueError("invalid parameter")
    if left==right or type(raw) is not bytes or len(raw)>4096:
        raise ValueError("invalid input")
    line,sep,_=raw.partition(b"\n")
    if not sep or not line.startswith(b" ") or not re.fullmatch(rb"[ a-zA-Z_0-9+:()\[\]%-]{1,192}",line):
        raise ValueError("invalid expression line")
    try:
        root=ast.parse(line.strip().decode("ascii"),mode="eval").body
    except (SyntaxError,RecursionError) as exc:
        raise ValueError("invalid syntax") from exc
    if sum(1 for _ in ast.walk(root))>64:
        raise ValueError("expression too large")

    def index(node):
        if node is None:
            return lambda n,k:None
        if isinstance(node,ast.Name) and node.id==right:
            return lambda n,k:k
        if isinstance(node,ast.Constant) and type(node.value) is int and 0<=node.value<=64:
            return lambda n,k:node.value
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="len"
                and len(node.args)==1 and isinstance(node.args[0],ast.Name) and node.args[0].id==left):
            return lambda n,k:n
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            value=index(node.operand)
            return lambda n,k:-value(n,k)
        if isinstance(node,ast.BinOp):
            a,b=index(node.left),index(node.right)
            if isinstance(node.op,ast.Add):
                return lambda n,k:a(n,k)+b(n,k)
            if isinstance(node.op,ast.Sub):
                return lambda n,k:a(n,k)-b(n,k)
            if isinstance(node.op,ast.Mod):
                return lambda n,k:a(n,k)%b(n,k)
        raise ValueError("unsupported index")

    def sequence(node):
        if isinstance(node,ast.Name) and node.id==left:
            return lambda n,k:tuple(range(n))
        if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Slice):
            source=sequence(node.value)
            a,b,c=map(index,(node.slice.lower,node.slice.upper,node.slice.step))
            return lambda n,k:source(n,k)[a(n,k):b(n,k):c(n,k)]
        if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):
            a,b=sequence(node.left),sequence(node.right)
            return lambda n,k:a(n,k)+b(n,k)
        raise ValueError("unsupported list operation")

    operation=sequence(root)
    def apply(n,k):
        if type(n) is not int or type(k) is not int or not 0<=k<=n<=64:
            raise ValueError("outside checked domain")
        return operation(n,k)
    return apply


def verify(left,right,raw,oracle,*,limit=32):
    """Host supplies a trusted oracle returning a tuple of original positions."""
    if type(limit) is not int or not 1<=limit<=64:
        raise ValueError("invalid domain")
    try:
        apply=parse(left,right,raw)
    except ValueError:
        return Verdict("unsupported")
    for n in range(limit+1):
        for k in range(n+1):
            expected=oracle(n,k)
            if type(expected) is not tuple or any(type(i) is not int or not 0<=i<n for i in expected):
                raise ValueError("invalid expected indices")
            try:
                got=apply(n,k)
            except (ValueError,ZeroDivisionError):
                got=None
            if got!=expected:
                return Verdict("wrong",(n,k,expected,got))
    return Verdict("pass")
