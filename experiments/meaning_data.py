"""Cross the requested quantity with capacity and an irrelevant identifier."""
from five_data import Path,read,save,NAMES,ops,headers,base,sha256,problem,verify,label
from five_decode import panels as historical

root=Path('runs/meaning-01')
parent=Path('runs/five-01')
models={'base':base,'parent':parent/'student.gguf','candidate':root/'candidate.gguf'}
domains=[
 ('A container fits {b} objects.', 'How many containers are required for {x} objects including the last partial one?',
  'How many empty slots remain when {x} objects use the minimum containers?',
  'Count the containers completely filled by {x} objects. Ignore a partial container.',
  'Count objects left over after filling whole containers from {x} objects.',
  'Count objects in {x} completely full containers.'),
 ('One team consists of {b} members.', 'Return the minimum teams needed to place all {x} participants, allowing one short team.',
  'How many additional people would complete the final team among {x} participants? Zero if exact.',
  'How many whole teams can be formed from {x} participants?',
  'How many of {x} participants cannot join a complete team?',
  'How many people play on {x} teams at full strength?'),
 ('Each envelope holds {b} tickets.', 'For {x} tickets, count envelopes used when packed tightly.',
  'For {x} tickets, find unused capacity in the fewest possible envelopes.',
  'With {x} tickets count only envelopes filled to capacity.',
  'Distribute {x} tickets into full envelopes only. How many tickets stay outside?',
  'What is the combined capacity of {x} envelopes?'),
 ('A database page holds {b} entries.', 'Allocate enough pages for {x} entries. Return the least page count.',
  'Allocate the fewest pages for {x} entries. Return the free slots.',
  'Count pages that {x} entries can fill completely.',
  'After writing complete pages from {x} entries, how many entries are still pending?',
  'Return the maximum entries stored in {x} pages.'),
 ('A complete row contains {b} trees.', 'How many rows will contain all {x} trees if all but possibly the last are full?',
  'How many more trees will fill a short row after planting {x} trees? Return zero for no short row.',
  'How many complete rows can be planted with {x} trees?',
  'Plant only complete rows from {x} trees. How many trees are not planted?',
  'How many trees grow in {x} complete rows?'),
 ('A filing cabinet has {b} drawers.', 'If {x} drawers are needed, how many cabinets must be bought?',
  'Buy just enough cabinets for {x} drawers. How many spare drawers does that give?',
  'If {x} drawers are in use, how many cabinets can have no spare drawers?',
  'Of {x} drawers, how many remain after assembling all possible complete cabinets?',
  'How many drawers do {x} cabinets provide?'),
 ('Each bolt supplies {b} meters of cloth.', 'How many bolts must be ordered to obtain at least {x} meters?',
  'When ordering the minimum bolts for {x} meters, how many meters are excess?',
  'How many entire bolts can be made from {x} meters?',
  'How many meters of {x} are left after making as many whole bolts as possible?',
  'How many meters of cloth come on {x} bolts?'),
 ('A complete pack includes {b} cards.', 'To pack {x} cards, how many packs are used, including a short pack?',
  'Using the fewest packs for {x} cards, how many cards are missing from the last if it is short? Otherwise zero.',
  'Pack {x} cards. Report the number of full packs excluding a short pack.',
  'How many of {x} cards remain loose after assembling all complete packs?',
  'Find the total cards in {x} complete packs.')]
unseen=[
 ('A lifeboat is rated for {b} people.', 'Report the fewest lifeboats to evacuate {x} people.',
  'How many places go unoccupied if {x} people evacuate in the smallest possible fleet?',
  'If only boats loaded to their rating leave, how many boats can depart with {x} people waiting?',
  'Send away every possible fully loaded boat. How many of the {x} people are still waiting?',
  'A fleet of {x} lifeboats is loaded to its rating. Report the number aboard.'),
 ('A bakery sells cartons of {b} eggs.', 'For a recipe calling for {x} eggs, how many cartons must be purchased?',
  'Buy just enough cartons for a recipe calling for {x} eggs. How many eggs are surplus?',
  'From {x} eggs, how many sealed cartons can be made if each must be full?',
  'Set aside all whole cartons from {x} eggs. How many individual eggs are outside those cartons?',
  'A customer buys {x} cartons. How many eggs change hands?'),
 ('A network link carries {b} samples per transmission.', 'How many transmissions deliver {x} samples when the final one may be short?',
  'For {x} samples, find the number of filler samples needed so that every transmission is full.',
  'How many transmissions of exactly the stated size can be sent from {x} samples without filler?',
  'Transmit only full payloads from {x} samples. How many samples remain unsent?',
  'How many samples arrive in {x} transmissions with no vacant slots?'),
 ('A gear moves a platform {b} millimeters per click.', 'How many clicks first reach or cross the {x} millimeter mark?',
  'Stop at the first click reaching or passing {x} millimeters. What is the overshoot in millimeters?',
  'How many clicks are allowed if travel may never exceed {x} millimeters?',
  'Make as many clicks as possible without exceeding {x} millimeters. What distance remains to the mark?',
  'Return the displacement in millimeters after {x} clicks.')]

def group(domain,n,b,ref,place):
    for op,question in zip(ops,domain[1:],strict=True):
        head,q=(s.format(x=n,b=b) for s in (domain[0],question))
        ident=f'Reference {ref}.' if ref else ''
        doc=' '.join(s for s in ([ident,head,q] if not place else [head,ident,q]) if s)
        text=f'def compute({n}: int) -> int:\n    """{doc} Input is 0 through 1024. Use integer arithmetic."""\n    return'
        yield dict(name=n,block=b,op=op,ref=ref,text=text)

def data():
    train=[]
    for i,domain in enumerate(domains):
        for j,n in enumerate(NAMES[:6]):
            for r,(a,b) in enumerate([(13,45),(26,58),(32,71)]):
                x,y=[(a,0),(b,0)],[(a,b),(b,a)]
                pair=[x,y,[(a,83),(b,83)]][(i+j+r)%3]
                for k,ref in pair:
                    train.extend(group(domain,n,k,ref,(i+j)%2))
    test=[]
    for i,domain in enumerate(unseen):
        for n in NAMES[8:10]:
            for ref in [0,39,84]:
                for k in (17,62):
                    test.extend(group(domain,n,k,ref,i%2))
    assert len({r['text'] for r in train+test})==len(train)+len(test)==1680
    return dict(train=train,test=test)

if __name__=='__main__':
    root.mkdir()
    plan=data()
    save(root/'plan.json',plan)
    print(sha256((root/'plan.json').read_bytes()).hexdigest())
