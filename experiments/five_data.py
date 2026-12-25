"""Role-matched integer problems. Freeze all domains before opening the trainer."""
from concept_data import Path,save,read,NAMES,problem,verify,headers,base
from concept_neighbors import label
from hashlib import sha256

root=Path('runs/five-01')
prior=Path('runs/concepts-01')
models={'base':base,'balanced':prior/'balanced.gguf','student':root/'student.gguf'}
ops=('ceil','pad','full','left','scale')

# Questions are ordered by the quantity requested, with the same input values.
def build(test):
    fresh=[
        ('Each gondola can carry {b} riders.',[
         'A party of {x} is waiting. How many gondolas must depart to move everyone in one wave?',
         'Seat all {x} riders in as few gondolas as possible. How many seats travel unoccupied?',
         'Dispatch a gondola only if every seat is taken. How many can leave with {x} waiting?',
         'With {x} waiting, how many people stay at the station after all possible packed gondolas depart?',
         'There are {x} gondolas with every seat occupied. How many riders are aboard?']),
        ('A mosaic strip consists of {b} stones.',[
         'A wall needs {x} stones. How many strips must be purchased if strips cannot be bought in parts?',
         'Buy the smallest supply of strips covering {x} stones. How many stones will be surplus?',
         'From {x} stones, how many intact strips can the artist assemble?',
         'Build as many intact strips as possible from {x} stones. Report the number of loose stones.',
         'The mural contains {x} intact strips. Find its stone count.']),
        ('A sensor emits packets with {b} readings apiece.',[
         'To send {x} readings including a final short packet, how many transmissions are made?',
         'For {x} readings, how many dummy readings must be appended so every transmitted packet has the same length?',
         'Only packets containing exactly {b} real readings are sent. Given {x} readings count transmissions.',
         'Buffer {x} readings and send every possible packet of real readings. How many readings are still buffered?',
         'The receiver has {x} packets with no dummy readings. Count real readings.']),
        ('A tunnel is drilled in advances of {b} meters.',[
         'How many advances will reach or pass a target of {x} meters for the first time?',
         'Stop on first reaching or passing {x} meters. By how many meters was the target exceeded?',
         'A length of {x} meters is available. How many advances can be made without going beyond it?',
         'After the most advances possible without passing {x} meters, how many meters remain to target?',
         'Find meters drilled after {x} advances.'])]
    train=[
        ('One group holds {b} items.',[
          'How many groups accommodate {x} items, counting a short group once?',
          'How many slots are vacant when {x} items occupy the fewest groups?',
          'For {x} items count only groups filled to capacity.',
          'After grouping {x} items how many individual items belong to no full group?',
          'Count items in {x} groups filled to capacity.']),
        ('A spool provides {b} feet of string.',[
          'For {x} feet, find the least spools to buy.',
          'Buying just enough spools for {x} feet, how many feet are excess?',
          'How many whole spools can be made from {x} feet?',
          'How many feet are left over after winding {x} feet onto whole spools?',
          'What length comes from {x} whole spools?']),
        ('A bus has {b} seats.',[
          'Count buses to take all {x} people, including a bus with a single passenger.',
          'Seat {x} people on the minimum buses. Count unused seats.',
          'Only fully occupied buses depart. How many depart for {x} people?',
          'With {x} people, how many wait after dispatching every possible full bus?',
          'How many passengers ride on {x} packed buses?']),
        ('One storage page contains {b} bytes.',[
          'How many pages must be allocated to store {x} bytes?',
          'How many zero bytes must be appended to align {x} bytes to the page size?',
          'How many complete pages can be written with {x} bytes?',
          'After writing full pages from {x} bytes how many bytes remain in memory?',
          'What is the capacity of {x} pages in bytes?']),
        ('A step is {b} units.',[
          'How many steps are required to cover at least {x} units?',
          'How far beyond {x} units does the shortest sufficient sequence of steps end?',
          'How many steps fit within {x} units?',
          'Walk as far as possible in steps without exceeding {x} units. Return distance still to walk.',
          'Return distance after {x} steps.']),
        ('The divisor is {b}.',[
          'Divide {x} and round upward.',
          'Return the smallest nonnegative addition to {x} making it divisible.',
          'Divide {x} and round downward.',
          'Find the nonnegative remainder of {x}.',
          'Return the product of {x} and the divisor.']),
        ('A full barrel holds {b} liters.',[
          'How many barrels are needed to keep all {x} liters?',
          'Store {x} liters tightly. Count liters of space left empty in the barrels used.',
          'How many barrels can be filled completely with {x} liters?',
          'Fill complete barrels only. How many liters of the original {x} are not stored?',
          'How many liters fit in {x} barrels?']),
        ('There are {b} files per complete archive.',[
          'Count archives for {x} files, including any incomplete one.',
          'Count extra files needed to make {x} files an exact multiple of the archive size.',
          'With {x} files return the number of complete archives, excluding a short one.',
          'How many files are in the partial archive for {x} files, zero if none?',
          'Return the number of files in {x} complete archives.'])]
    for domain,(intro,questions) in enumerate(fresh if test else train):
        for i,n in enumerate(NAMES[9:] if test else NAMES[:6]):
            for j,b in enumerate((12,27,59) if test else (3,5,8,11,16,24,37,64)):
                if not test and (i+j+domain)%2:
                    continue
                for op,q in zip(ops,questions,strict=True):
                    s=(intro+' '+q).format(x=n,b=b)
                    p=f'def compute({n}: int) -> int:\n    """{s} Input is 0 through 1024. Use integer arithmetic."""\n    return'
                    yield dict(text=p,name=n,block=b,op=op,domain=domain)

if __name__=='__main__':
    root.mkdir()
    data=dict(train=list(build(False)),test=list(build(True)))
    allrows=data['train']+data['test']
    assert len({t['text'] for t in allrows})==len(allrows)==1140
    assert all(verify(problem(t),label(t).encode())=='pass' for t in allrows)
    save(root/'plan.json',data)
    print(sha256((root/'plan.json').read_bytes()).hexdigest())
