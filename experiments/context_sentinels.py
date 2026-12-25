"""Broader output drift check. Identity is not an oracle of correctness."""
import sys
from pathlib import Path
from context_eval import Engine,MODEL,generate,stage,save

PROMPTS=[
    'def largest(numbers):\n    """Find the largest element."""\n    return',
    'def reverse(text):\n    return',
    'def empty(items):\n    """Is this list empty?"""\n    return',
    'def mean(values):\n    """Arithmetic mean."""\n    return',
    'def hypotenuse(x, y):\n    return',
    'def is_odd(n):\n    return',
    'def triangle_area(base, height):\n    return',
    'def square(n):\n    return',
    'def fahrenheit(celsius):\n    return',
    'def unique(values):\n    return',
    'def distance(x1, x2):\n    return',
    'def triple(x):\n    return',
    'int square(int x) { return',
    'int main() {\n    std::cout <<',
    'double average(double a, double b) { return',
    'bool is_even(int n) { return',
    'function capitalize(name) {\n    return',
    'const double = x =>',
    'function add(a,b) { return',
    'function sortNumbers(values) {\n    return',
    'SELECT COUNT(*) FROM orders WHERE',
    'SELECT city, SUM(amount) FROM sales GROUP BY',
    'SELECT name FROM students ORDER BY',
    'CREATE TABLE notes (id INTEGER PRIMARY KEY,',
    'The capital of France is',
    'The first month of the year is',
    'Water freezes at zero degrees',
    'The chemical symbol for oxygen is',
    '2 + 3 =',
    '12 * 4 =',
    '8 - 2 =',
    'A triangle has',
]


def run(root):
    with Engine(MODEL,backend='metal',kv_format='int4',slots=1024,concurrency=8) as e:
        slot=stage(e,root)
        rows=[generate(e,'',PROMPTS,[v]*len(PROMPTS)) for v in (0,slot)]
        if not e._retire(slot):
            raise RuntimeError('retire')
    changed=[i for i,(x,y) in enumerate(zip(*rows,strict=True)) if x!=y]
    save(root/'sentinels.json',dict(prompts=PROMPTS,base=rows[0],context=rows[1],changed=changed))
    print(len(PROMPTS),changed)


if __name__=='__main__':
    run(Path(sys.argv[1]))
