"""Find the variable interior of a common training template without reading labels."""


def interiors(prompts):
    if len(prompts) < 2 or len({tuple(row) for row in prompts}) != len(prompts):
        raise ValueError("need distinct training prompts")
    limit = min(map(len, prompts))
    left = 0
    while left < limit and len({row[left] for row in prompts}) == 1:
        left += 1
    right = 0
    while right < limit-left and len({row[-1-right] for row in prompts}) == 1:
        right += 1
    if not left or not right or left + right >= limit:
        raise ValueError("expected a variable interior with shared boundaries")
    return [(left, len(row)-right) for row in prompts]


def crossed_spans(prompts):
    """Locate instruction and input positions in an aligned 2x2 token grid.

    Rows are instructions, columns are inputs. Reject ambiguous tokenization
    instead of assigning a joint or fixed token to either role.
    """
    if len(prompts) != 2 or any(len(row) != 2 for row in prompts):
        raise ValueError("expected two instructions and two inputs")
    rows = [ids for row in prompts for ids in row]
    if any(type(t) is not int or t < 0 for ids in rows for t in ids):
        raise ValueError("invalid token")
    if len({len(ids) for ids in rows}) != 1:
        raise ValueError("unaligned prompts")
    locations = {"instruction": [], "operand": []}
    for i, (a, b, c, d) in enumerate(zip(*rows, strict=True)):
        if a == b == c == d:
            continue
        if a == b and c == d:
            locations["instruction"].append(i)
        elif a == c and b == d:
            locations["operand"].append(i)
        else:
            raise ValueError("token depends on both instruction and operand")
    result = {}
    for name, ids in locations.items():
        if (not ids or ids[-1] - ids[0] + 1 != len(ids)
                or ids[0] == 0 or ids[-1] == len(rows[0])-1):
            raise ValueError("expected distinct contiguous interior spans")
        result[name] = (ids[0], ids[-1]+1)
    return result
