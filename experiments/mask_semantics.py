"""Check straight-line bitwise expressions by their four possible input bit pairs."""
import ast
import re

# The low bit represents 00, then 01, 10 and 11.
TARGETS={"^":6,"&":8,"|":14}


def signature(text,left,right):
    """Return a four-bit truth table, or None for unsupported syntax."""
    if (left==right or not isinstance(text,str) or len(text)>256
            or not re.fullmatch(r"[a-z_ &|^~()\t]+",text)):
        return None
    names={left:12,right:10}

    def visit(node):
        if isinstance(node,ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Invert):
            return visit(node.operand)^15
        if isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.BitAnd):
                return a&b
            if isinstance(node.op,ast.BitOr):
                return a|b
            if isinstance(node.op,ast.BitXor):
                return a^b
        raise ValueError("unsupported expression")

    try:
        return visit(ast.parse(text.strip(),mode="eval").body)
    except (SyntaxError,ValueError):
        return None


def classify(task,row):
    if not row["ended"]:
        return {"status":"unfinished"}
    table=signature(row["line"],task.left,task.right)
    if table is None:
        return {"status":"unsupported"}
    target=TARGETS[task.target]
    if table==target:
        return {"status":"correct"}
    # A difference at bit zero suffices even if inversion sets higher bits.
    pair=next(i for i in range(4) if (table^target)&(1<<i))
    return dict(status="wrong",x=pair>>1,y=pair&1,got_bit=(table>>pair)&1,expected_bit=(target>>pair)&1)


def retention(base,candidate):
    """Account for every prior success, including replacements we cannot verify."""
    if not base or set(base)!=set(candidate):
        raise ValueError("incomplete semantic comparison")
    def successes(rows):
        return {key for key,value in rows.items() if value["status"]=="correct"}
    a,b=successes(base),successes(candidate)
    return dict(wins=sorted(b-a),losses=sorted(a-b),retained=not bool(a-b))
