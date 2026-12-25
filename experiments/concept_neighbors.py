"""A single follow-up comparison including neighboring operations."""
from concept_data import root,read,save,NAMES,problem,target,verify,Path

def rows(test):
    if test:
        cases=[
            ('The warehouse loads {x} cans onto pallets that take {b} cans each.',
             ('Find the number of pallets to dispatch all cans.', 'Find how many positions go unfilled on the minimum pallets needed.',
              'Only ship completely filled pallets. How many can ship?', 'How many cans stay behind if only completely filled pallets leave?',
              'Instead take {x} fully loaded pallets. How many cans is that?')),
            ('An album has room for {b} stamps on each page. You own {x} stamps.',
             ('How many pages will hold your collection?', 'How many blank spots will there be on the minimum pages used?',
              'Count pages you can fill completely.', 'How many stamps are left over after filling as many whole pages as possible?',
              'How many stamps would fill {x} pages exactly?'))]
    else:
        cases=[
            ('There are {x} items and {b} fit in one container.',
             ('How many containers are necessary including any partial one?', 'How many extra items would finish the last container? Zero if full.',
              'Count completely filled containers only.', 'Count the leftover items after removing complete containers.',
              'For {x} full containers of {b}, give the total item count.')),
            ('Divide {x} by {b}.',
             ('Return the ceiling quotient.', 'What minimum amount added to the dividend makes it divisible?',
              'Return the floor quotient.', 'Return the remainder.', 'Instead multiply the two values.')),
            ('Packages contain {b} units each.',
             ('Return the minimum packages for {x} units.', 'Return unused capacity when packing {x} units tightly.',
              'How many full packages can be built from {x} units? Ignore the rest.',
              'How many units remain after making whole packages from {x}?', 'Count units in {x} complete packages.')),
            ('Process {x} records in batches of {b}.',
             ('Find the total batches including a short one.', 'Find the missing records in the last batch or zero when full.',
              'Count whole batches excluding any partial batch.', 'Return the number of records outside all full batches.',
              'Return the record count for {x} batches at full capacity.'))]
    for intro,questions in cases:
        for x in (NAMES[8:] if test else NAMES[:6]):
            for b in ((14,31,67) if test else (3,8,16,37)):
                for op,q in zip(('ceil','pad','full','left','scale'),questions,strict=True):
                    doc=(intro+' '+q).format(x=x,b=b)
                    p=f'def compute({x}: int) -> int:\n    """{doc} Input is 0 through 1024. Use integer arithmetic."""\n    return'
                    yield dict(name=x,block=b,op=op,text=p)

def label(t):
    return target(t) if t['op'] in ('ceil','pad') else problem(t).correction()

if __name__=='__main__':
    data=dict(train=list(rows(False)),test=list(rows(True)))
    tasks=data['train']+data['test']
    assert len({t['text'] for t in tasks})==len(tasks)
    assert set(t['text'] for t in tasks).isdisjoint(t['text'] for t in read(root/'legacy.json'))
    assert all(verify(problem(t),label(t).encode())=='pass' for t in tasks)
    save(root/'neighbors.json',data)
