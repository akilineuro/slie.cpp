"""Host-only intake. A proposal cannot authorize itself or supply executable proof code."""
import re
from .intake import _run


def motion_lesson(proposal):
    """Check a polynomial identity, never an empirical measurement or arbitrary prose."""
    fields = {'kind', 'acceleration', 'velocity', 'quadratic'}
    if type(proposal) is not dict or len(proposal) != len(fields) or set(proposal) != fields:
        return None
    if type(proposal['kind']) is not str or proposal['kind'] != 'constant_acceleration':
        return None
    a, v, k = (proposal[key] for key in ('acceleration', 'velocity', 'quadratic'))
    if any(type(n) is not int for n in (a, v, k)):
        return None
    if not (-20 <= a <= 20 and -10 <= v <= 10 and -10 <= k <= 10):
        return None
    # x(0)=0, x'(0)=v by construction. x''(t)=2k must equal a identically.
    if 2*k != a:
        return None
    linear = f'+ {v}' if v >= 0 else f'- {-v}'
    prompt = (f'Constant acceleration {a} m/s^2, initial position 0 m, initial velocity {v} m/s. '
              f'For x(t) = k*t*t {linear}*t, give only the integer k.\nAnswer:')
    return prompt, a//2


def probe_motion(lesson, cli, model, check):
    prompt, answer = lesson
    seen = []
    for _ in range(2):
        check()
        raw = _run([cli, 'generate', model, prompt, '--temperature', '0', '--max-tokens', '10'])
        first, newline, _ = raw.partition(b'\n')
        if not newline or not re.fullmatch(rb' *[+-]?[0-9]{1,6} *', first):
            return None
        seen.append(int(first))
    if seen[0] != seen[1] or seen[0] == answer:
        return None
    check()
    payload = ''.join(x.encode().hex()+'\n' for x in (prompt, prompt+f' {answer}\n'))
    rows = _run([cli, 'tokenize-batch', model], payload.encode()).splitlines()
    if len(rows) != 2:
        raise ValueError('expected two tokenizer results')
    prefix, full = [tuple(map(int, line.split())) for line in rows]
    if not prefix or len(full)<=len(prefix) or full[:len(prefix)]!=prefix:
        raise ValueError('invalid token boundary')
    return len(prefix), full
