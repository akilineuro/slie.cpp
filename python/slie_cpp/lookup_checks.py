"""Bounded first-line validation for private, host-controlled membership probes."""
import keyword
import re


def _kind(keys,queries):
    kind=None
    for group in (keys,queries):
        if type(group) is not list or not 1<=len(group)<=4096:
            return None
        for item in group:
            if type(item) is not tuple and type(item) is not list:
                return None
            if kind is None:
                kind=type(item)
            if type(item) is not kind or len(item)!=2:
                return None
            if any(type(n) is not int or n.bit_length()>64 for n in item):
                return None
    return kind


def checked_lookup(name,keys,queries,completion,*,trusted=False):
    """Return a single validated suffix for a trusted 'return' prefix or None.

    Host supplies the actual lists of integer pairs and an unshadowed set
    builtin. Only the lookup is replaced. This does not verify speed, grant
    authorization, or establish the origin of host-supplied evidence.
    """
    if (trusted is not True or type(name) is not str or
            not re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]{0,127}",name) or
            keyword.iskeyword(name) or name in ("set","__debug__") or
            type(completion) is not bytes or len(completion)>4096):
        return None
    kind=_kind(keys,queries)
    if kind is None:
        return None
    line,sep,_=completion.partition(b"\n")
    if not sep or not line.startswith(b" "):
        return None
    expr=line.strip(b" \t")
    ident=name.encode("ascii")
    if expr==ident or (kind is tuple and expr==b"set("+ident+b")"):
        return b" "+expr+b"\n"
    return None
