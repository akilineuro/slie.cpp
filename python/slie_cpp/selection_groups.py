"""Bind host-declared comparison groups to already authorized repair positions."""


def alternatives(rows, groups):
    if groups is None:
        return {}
    if type(groups) is not list or not 1 <= len(groups) <= len(rows):
        raise ValueError("invalid selection groups")
    result = {}
    for group in groups:
        if type(group) is not list or not 2 <= len(group) <= len(rows):
            raise ValueError("invalid selection group")
        for index in group:
            if (
                type(index) is not int
                or not 0 <= index < len(rows)
                or index in result
                or rows[index]["repair"] is not True
            ):
                raise ValueError("expected disjoint repair indices")
            result[index] = None
        labels = {rows[i]["target"] for i in group}
        if len(labels) < 2:
            raise ValueError("comparison needs distinct verified repair targets")
        for i in group:
            result[i] = sorted(labels - {rows[i]["target"]})
    return result
