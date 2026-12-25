"""Local integer code-completion trial. Interpret only a small arithmetic grammar."""
import ast
from dataclasses import asdict, dataclass
import operator
import re

OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
       ast.FloorDiv:operator.floordiv, ast.Mod:operator.mod}
DOMAIN = [(n,k) for n in range(65) for k in range(1,17)]
LIMIT = 24
EPOCHS = 24
POLICY = dict(min_repairs=1, min_train_failures=2, min_net_gain=1,
              min_mean_nll_gain=.01, max_retention_nll_increase=.02, max_losses=0)


@dataclass(frozen=True)
class Task:
    name: str
    x: str
    y: str
    kind: str
    description: str
    style: str

    @property
    def prompt(self):
        desc = self.description.format(x=self.x,y=self.y)
        args = f"{self.x}, {self.y}"
        if self.style=="typed":
            args = f"{self.x}: int, {self.y}: int"
        header = f"def {self.name}({args}):"
        if self.style=="comment":
            return f"# {desc}\n{header}\n    return"
        return f'{header}\n    """{desc}"""\n    return'

    @property
    def answer(self):
        x,y = self.x,self.y
        return " "+dict(up=f"({x} + {y} - 1) // {y} * {y}", down=f"{x} // {y} * {y}",
                        count=f"({x} + {y} - 1) // {y}", remainder=f"{x} % {y}",
                        quotient=f"{x} // {y}")[self.kind]


def oracle(kind,n,k):
    # Repeated addition keeps the reference independent of the target formula.
    floor = groups = 0
    while floor+k<=n:
        floor += k
        groups += 1
    return dict(up=floor if floor==n else floor+k,down=floor,
                count=groups+int(floor<n),remainder=n-floor,quotient=groups)[kind]


def arithmetic(node, env):
    if isinstance(node,ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node,ast.Constant) and type(node.value) is int and node.value<=64:
        return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
        return -arithmetic(node.operand,env)
    if isinstance(node,ast.BinOp) and type(node.op) in OPS:
        value = OPS[type(node.op)](arithmetic(node.left,env),arithmetic(node.right,env))
        if abs(value)<=1_000_000:
            return value
    raise ValueError("outside grammar")


def check(task, expression):
    if not isinstance(expression,str) or not re.fullmatch(r"[a-zA-Z0-9_ +*/%()\t-]{1,128}",expression):
        return False
    try:
        tree = ast.parse(expression.strip(),mode="eval")
        if sum(1 for _ in ast.walk(tree))>48:
            return False
        return all(arithmetic(tree.body,{task.x:n,task.y:k})==oracle(task.kind,n,k)
                   for n,k in DOMAIN)
    except (SyntaxError,ValueError,ZeroDivisionError,RecursionError):
        return False


def targets(style, specs):
    return [Task(name,x,y,"up",desc,style) for name,x,y,desc in specs]


TRAIN = targets("plain",[
 ("align_up","n","k","Round {x} up to a multiple of {y}."),
 ("padded_size","size","block","Return the smallest multiple of {y} at least {x}."),
 ("reserve_bytes","used","unit","Round {x} bytes up to a whole number of {y}-byte units."),
 ("round_to_step","value","step","Ceiling of {x} to a multiple of {y}."),
 ("pad_length","length","width","Pad {x} to a multiple of {y}, leaving exact multiples unchanged."),
 ("page_capacity","amount","page","Return the least multiple of {y} covering {x}."),
 ("ceil_multiple","a","b","Round {x} upwards to the nearest multiple of {y}."),
 ("align_offset","offset","stride","First multiple of {y} greater than or equal to {x}.")])
PRIMARY = targets("typed",[
 ("packed_extent","total","chunk","Smallest chunk-aligned size no smaller than {x}."),
 ("round_up_multiple","number","factor","Round {x} up to an integer multiple of {y}."),
 ("capacity_for","items","pack","Return slots in the minimum number of full packs fitting {x} items."),
 ("grid_ceiling","point","spacing","Find the lowest multiple of {y} not below {x}."),
 ("padded_width","pixels","tile","Round {x} pixels up to a whole number of tiles of width {y}."),
 ("ceil_to_unit","x","unit","Least multiple of {y} at or above {x}.")])
CONFIRM = targets("comment",[
 ("storage_span","bytes_used","sector","Return the smallest multiple of {y} covering {x}."),
 ("round_to_batch","samples","batch","Round {x} up to a whole multiple of {y}."),
 ("align_boundary","pos","interval","First {y} boundary at or beyond {x}, starting at zero."),
 ("padded_rows","rows","group","Pad {x} up to a multiple of {y}."),
 ("ceiling_step","v","s","Least integer divisible by {y} and no less than {x}."),
 ("allocated_space","requested","quantum","Round {x} upward to the nearest multiple of {y}.")])


def controls(style,x,y,names):
    specs = [("down","Round {x} down to a multiple of {y}."),
             ("count","Minimum number of groups of size {y} to hold {x} items."),
             ("remainder","Remainder after dividing {x} by {y}."),
             ("quotient","Integer floor of {x} divided by {y}."),
             ("down","Largest multiple of {y} no larger than {x}."),
             ("count","Round the quotient of {x} and {y} up to an integer."),
             ("remainder","How many items remain after packing {x} into full groups of {y}?"),
             ("quotient","How many complete groups of {y} fit into {x}?")]
    return [Task(name,x,y,k,d,style) for name,(k,d) in zip(names.split(),specs,strict=True)]


SPLITS = dict(train=TRAIN,
 replay=controls("plain","n","k","align_down groups_needed mod floor_div lower_multiple ceil_div leftover complete_groups"),
 primary=PRIMARY,
 retention=controls("typed","size","block","truncate_size blocks_needed tail_size divide_floor floor_multiple block_count unfilled_bytes full_blocks"),
 confirmation=CONFIRM,
 confirm_retention=controls("comment","value","unit","round_down units_required residual quotient grid_floor divide_up extra_items whole_units"))


def protocol():
    tasks = sum(SPLITS.values(),[])
    if len(set(t.name for t in tasks))!=len(tasks) or len(set(t.prompt for t in tasks))!=len(tasks):
        raise ValueError("overlap")
    if not all(check(t,t.answer) for t in tasks):
        raise ValueError("invalid target")
    return dict(policy=POLICY,epochs=EPOCHS,limit=LIMIT,seed=42,backend="cpu-q8-fp32",
                domain=DOMAIN,conditions=["base","replay","protected"],
                splits={s:[dict(**asdict(t),prompt=t.prompt,answer=t.answer) for t in rows]
                        for s,rows in SPLITS.items()})
