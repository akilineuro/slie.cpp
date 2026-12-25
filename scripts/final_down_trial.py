"""Fixed, paired first-line transfer and retention trial for check_final_down."""
import ast
import operator
import subprocess
import sys
from itertools import product

TASKS = [
    ("^", "delta_register", "incoming_mask", "outgoing_mask", "Set a bit when the two registers differ there."),
    ("^", "isolate_changes", "before", "after", "Return the bits that changed between these two snapshots."),
    ("^", "odd_members", "red", "blue", "Keep positions present in exactly one of the two integer masks."),
    ("^", "asymmetric_bits", "alpha", "beta", "Compute the symmetric difference of two bitmaps."),
    ("^", "patch_flags", "state", "toggles", "Flip every bit of state marked in toggles."),
    ("^", "cancel_matches", "left_mask", "right_mask", "Return the non-overlapping bits of the two masks."),
    ("&", "joint_access", "incoming_mask", "outgoing_mask", "Preserve just the flags enabled in both masks."),
    ("&", "same_ones", "before", "after", "Keep the bits set in both snapshots."),
    ("&", "both_sets", "red", "blue", "Compute the bitwise intersection of these two integers."),
    ("|", "available_bits", "incoming_mask", "outgoing_mask", "Include all bits set in either mask or both."),
    ("|", "add_permissions", "state", "toggles", "Turn on all bits of toggles in state."),
    ("|", "bitmap_union", "left_mask", "right_mask", "Return the bitwise union of the two masks."),
    ("+", "total_yield", "east", "west", "Return the sum of the two harvest counts."),
    ("-", "remaining_units", "stock", "sold", "Subtract sold from stock."),
    ("*", "tile_count", "rows", "columns", "Return the product of the dimensions."),
    ("%", "cycle_position", "ticks", "period", "Return ticks modulo period."),
]

def collect(binary, model, *, tasks=TASKS, mode="--compare"):
    data = "".join(f"def {name}({a}, {b}):\n{desc}\n" for _, name, a, b, desc, *_ in tasks)
    result = subprocess.run([binary, model, mode], input=data, text=True,
                            stdout=subprocess.PIPE, check=True)
    print(result.stdout, end="")
    return result.stdout


EXPECTED = {"^": operator.xor, "&": operator.and_, "|": operator.or_,
            "+": operator.add, "-": operator.sub, "*": operator.mul, "%": operator.mod}
ALLOWED = {ast.BitXor: operator.xor, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
           ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Mod: operator.mod}

def correct(task, expression):
    symbol, _, a, b, _, *order = task
    if order == ["reverse"]:
        a, b = b, a
    elif order:
        raise ValueError("unknown operand order")
    try:
        node = ast.parse(expression.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return False
    if not isinstance(node, ast.BinOp) or type(node.op) not in ALLOWED:
        return False
    if not all(isinstance(x, ast.Name) and x.id in (a, b) for x in (node.left, node.right)):
        return False
    operation = ALLOWED[type(node.op)]
    for i, j in product(range(16), repeat=2):
        if symbol == "%" and j == 0:
            continue
        values = {a: i, b: j}
        try:
            if operation(values[node.left.id], values[node.right.id]) != EXPECTED[symbol](i, j):
                return False
        except ZeroDivisionError:
            return False
    return True

def passes_screen(results, k, tasks=TASKS):
    if k not in (1, 2) or len(results) != len(tasks):
        raise ValueError("invalid comparison")
    if any(symbol != task[0] or len(hits) != 3 or not all(type(x) is bool for x in hits)
           for (symbol, hits), task in zip(results, tasks)):
        raise ValueError("invalid comparison")
    return (any(symbol == "^" and hits[k] and not hits[0] for symbol, hits in results)
            and all(not hits[0] or hits[k] for _, hits in results))

def score(raw, tasks=TASKS, names=("base", "plain", "protected")):
    rows = [line.split(" ")[1:] for line in raw.splitlines() if line.startswith("PRED ")]
    if len(rows) != len(tasks) or any(len(row) != 3 for row in rows):
        raise ValueError("incomplete comparison")
    results = []
    for task, row in zip(tasks, rows):
        answers = [bytes.fromhex(value).decode(errors="replace") for value in row]
        hits = [correct(task, value) for value in answers]
        print(task[1], "".join(str(int(x)) for x in hits), repr(answers))
        results.append((task[0], hits))
    for label, xor in [("transfer", True), ("retention", False)]:
        trials = [hits for symbol, hits in results if (symbol == "^") == xor]
        for k, name in enumerate(names):
            print(label, name, sum(t[k] for t in trials), "/", len(trials),
                  "gains", sum(t[k] and not t[0] for t in trials),
                  "losses", sum(t[0] and not t[k] for t in trials))
    for k, name in enumerate(names[1:], 1):
        print(name, "passes screen" if passes_screen(results, k, tasks) else "reject")
    return results

if __name__ == "__main__":
    score(collect(*sys.argv[1:]))
