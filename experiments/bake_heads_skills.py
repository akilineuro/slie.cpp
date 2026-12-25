"""Unrehearsed Python completions. Inspect changed expressions without executing them."""
from bake_heads_eval import save,read,Path,sys,generate
import ast

PROMPTS=[
    ('square_area(side)','Return the area of a square.'),
    ('last_element(values)','Return the final entry in the list.'),
    ('first_element(values)','Return the initial entry in the list.'),
    ('palindrome(text)','Check if text reads the same backwards.'),
    ('starts_with(text, prefix)','Does text start with prefix?'),
    ('reverse_string(s)','Return the string reversed.'),
    ('lowercase(text)','Convert the string to lowercase.'),
    ('is_divisible(a, b)','Check whether a is divisible by b.'),
    ('absolute(x)','Return the absolute value.'),
    ('smallest(seq)','Find the smallest item.'),
    ('total(seq)','Sum all the values.'),
    ('count_items(seq)','Return the number of entries.'),
    ('sorted_copy(xs)','Return elements in increasing order.'),
    ('celsius(f)','Convert Fahrenheit to Celsius.'),
    ('average(a, b)','Calculate the arithmetic mean.'),
    ('midpoint(left, right)','Return the numerical midpoint.'),
    ('rectangle_area(w, h)','Calculate the area.'),
    ('perimeter(w, h)','Return the perimeter of the rectangle.'),
    ('increment(num)','Increase by one.'),
    ('double(num)','Return twice the input.'),
]


def canonical(r):
    s=bytes.fromhex(r['raw']).split(b'\n')[0].decode(errors='replace').strip()
    try:
        return ast.dump(ast.parse(s,mode='eval'))
    except (SyntaxError,ValueError):
        return s


if __name__=='__main__':
    root=Path(sys.argv[1])
    name=sys.argv[2]
    prompts=[f'def {f}:\n    """{doc}"""\n    return' for f,doc in PROMPTS]
    assert not set(prompts)&{r['text'] for r in read(root/'protect/data.json')['rows']}
    for tag,h in [('plain',''),('catalog',Path('runs/relations-01/prefix.txt').read_text())]:
        a,b=[generate(model,h,prompts) for model in [Path('models/qwen.gguf'),root/(name+'.gguf')]]
        save(root/f'{tag}.{name}.skills.json',dict(prompts=prompts,before=a,after=b))
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            if canonical(x)!=canonical(y):
                print(tag,i,bytes.fromhex(x['raw']),bytes.fromhex(y['raw']),flush=True)
