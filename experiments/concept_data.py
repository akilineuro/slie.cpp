"""Freeze task families before probing. Test domains are excluded from training and diagnostics."""
from packing_trial import Packing,NAMES,headers,Path,read,save,base,banks,verify
import hashlib

root=Path('runs/concepts-01')
old=Path('runs/packing-01')
models={'base':base,'previous':old/'e3.gguf','principle':root/'principle.gguf'}

def pair(name,b,stem,count,space):
    for op,q in [('ceil',count),('pad',space)]:
        text=(stem+' '+q).format(x=name,b=b)
        p=f'def compute({name}: int) -> int:\n    """{text} Input is 0 through 1024. Use integer arithmetic."""\n    return'
        yield dict(name=name,block=b,op=op,text=p)

def problem(t):
    return Packing(t['name'],t['block'],t['op'],0)

def target(t):
    n,b=t['name'],t['block']
    # Copy the actual capacity, even when the subtraction crosses a digit boundary.
    expr=f'({n} + {b} - 1) // {b}' if t['op']=='ceil' else f'(-{n}) % {b}'
    return ' '+expr+'\n\n'

def plan():
    training=[
        ('Pack {x} objects in boxes of {b}, filling each before opening another.',
         'How many boxes are used?', 'How many empty spaces are left inside the boxes used?'),
        ('A page holds {b} entries. Store {x} entries as tightly as possible.',
         'Find the fewest pages required.', 'Find the total unused slots on the allocated pages.'),
        ('Group {x} messages into frames of {b}.',
         'Count the frames, including any incomplete frame.', 'Count the filler messages needed to complete the final frame, zero if exact.'),
        ('Given {x} records and groups of size {b}.',
         'Return the quotient rounded up. A remainder needs one more group.',
         'Return how much must be added to reach the next multiple, including zero when already aligned.'),
        ('Each van seats {b} people. Carry {x} people with the fewest vans.',
         'Return the vans required.', 'Return the number of vacant seats in those vans.'),
        ('Assign {x} jobs to servers with room for {b} jobs each. Use as few servers as possible.',
         'Count occupied servers.', 'Count free job slots on occupied servers.'),
        ('{x} bytes are written in chunks of {b}.',
         'How many chunks cover the data?', 'How many extra bytes pad the data to complete chunks?'),
        ('Split {x} items into blocks with capacity {b}.',
         'Find the minimum block count.', 'Find the shortfall in the partially filled block or zero if none.')]
    dev=[('A reel takes {b} meters of wire. Wind {x} meters onto the minimum number of reels.',
          'Count reels taken.', 'Count meters of unused capacity in the reels taken.'),
         ('Place {x} tokens into racks of {b} without gaps.',
          'How many racks must be opened?', 'How many more tokens would exactly fill the open racks?')]
    fresh=[('A printer lays out {x} labels, {b} to a sheet, starting a new sheet only when necessary.',
            'What is the sheet count?', 'How many label positions stay blank on the sheets printed?'),
           ('Each cabin sleeps {b} guests. Book as few cabins as possible for {x} guests.',
            'Report the number of cabins booked.', 'Report the number of beds going spare in the booking.'),
           ('A factory cuts {x} pieces from rods yielding {b} pieces apiece. Minimize rods consumed.',
            'How many rods are consumed?', 'How many additional pieces could be cut from the rods consumed?')]
    result={'train':[],'dev':[],'fresh':[]}
    for j,wording in enumerate(training):
        for i,n in enumerate(NAMES[:6]):
            for b in (3,5,8,11,16,24,37,64):
                if (i+j+b)%2==0:
                    result['train'].extend(pair(n,b,*wording))
    for w in dev:
        for n in NAMES[6:8]:
            for b in (6,17,29,42):
                result['dev'].extend(pair(n,b,*w))
    for w in fresh:
        for n in NAMES[8:]:
            for b in (9,23,48,71):
                result['fresh'].extend(pair(n,b,*w))
    rows=sum(result.values(),[])
    assert len({t['text'] for t in rows})==len(rows)
    assert {t['text'] for t in rows}.isdisjoint(t.prompt() for tasks in banks.values() for t in tasks)
    return result

if __name__=='__main__':
    root.mkdir()
    data=plan()
    save(root/'plan.json',data)
    print(hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),{k:len(v) for k,v in data.items()})
