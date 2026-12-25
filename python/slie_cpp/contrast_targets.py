"""Pick a pair of verified continuations on a shared generated prefix."""
from .scope_checks import contrast


def select(tasks,traces,options,pieces):
    """Return (prefix, first target, second target) or None for ineligible traces."""
    def decode(tokens):
        if (type(tokens) is not tuple or not 1<=len(tokens)<=32 or
                any(type(t) is not int or t<0 or t not in pieces or
                    type(pieces[t]) is not bytes or not pieces[t] for t in tokens)):
            raise ValueError("invalid token trace")
        if any(b"\n" in pieces[t] for t in tokens[:-1]):
            raise ValueError("trace continues beyond first line")
        return b"".join(pieces[t] for t in tokens)

    if len(traces)!=2 or len(options)!=2 or not all(1<=len(v)<=16 for v in options):
        raise ValueError("expected two bounded groups")
    def first(tokens):
        line,sep,_ = decode(tokens).partition(b"\n")
        return line+sep
    initial = contrast(*tasks,*map(first,traces))
    if initial.both or "unsupported" in (initial.whole,initial.term):
        return None
    choices = []
    for a in options[0]:
        for b in options[1]:
            if not contrast(*tasks,decode(a),decode(b)).both:
                raise ValueError("unverified completion")
            for j,(x,y) in enumerate(zip(a,b)):
                if x==y:
                    continue
                prefix = a[:j]
                if not all(len(t)>j and t[:j]==prefix for t in traces):
                    break
                if (not pieces[x].strip() or not pieces[y].strip() or
                        pieces[x].strip()==pieces[y].strip()):
                    break
                if ((initial.whole=="pass" and traces[0][j]!=x) or
                        (initial.term=="pass" and traces[1][j]!=y)):
                    break
                unchanged = int(traces[0][j]==x)+int(traces[1][j]==y)
                if unchanged<2:
                    choices.append(((j,unchanged),(prefix,x,y)))
                break
    return max(choices,key=lambda row:row[0])[1] if choices else None
