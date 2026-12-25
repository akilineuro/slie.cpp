"""Finite-domain integer coding tasks. No eval, calls or arbitrary training text."""
import ast
from dataclasses import dataclass
import operator
import time

NAMES=('size','count','length','total','width','items','used','payload','amount','extent','volume','units')
LIMIT=1024


@dataclass(frozen=True)
class Packing:
    name: str
    block: int
    op: str
    style: int

    def __post_init__(self):
        if (type(self.name) is not str or self.name not in NAMES or
                type(self.block) is not int or not 2<=self.block<=128 or
                type(self.style) is not int or self.style not in range(3) or
                self.op not in ('ceil','pad','full','left','scale')):
            raise ValueError('unsupported packing task')

    def prompt(self):
        n,b=self.name,self.block
        doc={
            'ceil':(f'How many blocks of capacity {b} are needed for {n} items? Count a partial block.',
                    f'Pack {n} records into batches of at most {b}. Return the minimum batch count.',
                    f'Each tray holds {b} pieces. Return the fewest trays that can hold all {n} pieces.'),
            'pad':(f'How many items must be added to {n} to reach a multiple of {b}? Zero if aligned.',
                   f'Pad {n} records to complete batches of {b}. Return the smallest number of extra records.',
                   f'Trays hold {b} pieces each. After packing {n} pieces tightly, return the number of empty spaces in the trays used.'),
            'full':(f'How many complete blocks of {b} fit in {n}? Ignore leftovers.',)*3,
            'left':(f'How many of {n} remain after making complete groups of {b}?',)*3,
            'scale':(f'Return the number of items in {n} full boxes of {b} each.',)*3
        }[self.op][self.style]
        return f'def compute({n}: int) -> int:\n    """{doc} Input is 0 through {LIMIT}. Use integer arithmetic."""\n    return'

    def correction(self):
        n,b=self.name,self.block
        expr={'ceil':f'({n} + {b-1}) // {b}', 'pad':f'(-{n}) % {b}',
              'full':f'{n} // {b}', 'left':f'{n} % {b}', 'scale':f'{n} * {b}'}[self.op]
        return ' '+expr+'\n\n'

    def expected(self,x):
        q,r=divmod(x,self.block)
        return {'ceil':q+int(r!=0),'pad':self.block-r if r else 0,
                'full':q,'left':r,'scale':x*self.block}[self.op]


OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
     ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}


def verify(task,raw):
    """Unknown expressions cannot become evidence of a demonstrated failure."""
    if type(raw) is not bytes or len(raw)>512:
        return 'unknown'
    line,sep,_=raw.partition(b'\n')
    if not sep or not line.startswith(b' ') or b'#' in line or b'\\' in line:
        return 'unknown'
    try:
        tree=ast.parse(line.strip().decode('ascii'),mode='eval')
        if len(list(ast.walk(tree)))>48:
            return 'unknown'
        def value(t,x):
            if isinstance(t,ast.Name) and t.id==task.name:
                return x
            if isinstance(t,ast.Constant) and type(t.value) is int and t.value.bit_length()<=24:
                return t.value
            if isinstance(t,ast.UnaryOp) and isinstance(t.op,ast.USub):
                return -value(t.operand,x)
            if isinstance(t,ast.BinOp) and type(t.op) in OPS:
                a,b=value(t.left,x),value(t.right,x)
                z=OPS[type(t.op)](a,b)
                if z.bit_length()<=63:
                    return z
            raise ValueError
        failed=False
        for x in range(LIMIT+1):
            failed |= value(tree.body,x)!=task.expected(x)
        return 'fail' if failed else 'pass'
    except (SyntaxError,ValueError,RecursionError,ZeroDivisionError):
        return 'unknown'


@dataclass(frozen=True)
class Permit:
    scope: str
    expires: int
    consent: bool=False


def admit(task, first, repeat, *, permit, scope, replay=False):
    """Only reconstruct allowlisted examples. Never interpolate user text or answers."""
    if (type(task) is not Packing or type(permit) is not Permit or permit.consent is not True
            or type(scope) is not str or not scope or permit.scope!=scope
            or type(permit.expires) is not int or permit.expires<=time.time()
            or type(first) is not bytes or type(repeat) is not bytes or first!=repeat):
        return None
    if verify(task,first)!=('pass' if replay else 'fail'):
        return None
    target=task.correction()
    if verify(task,target.encode())!='pass':
        raise ArithmeticError('correction failed verification')
    return dict(text=task.prompt(),target=target,w=0.5 if replay else 1.)
