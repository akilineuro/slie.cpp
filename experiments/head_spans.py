"""Prompt-only quantity candidates. Mask values before computing relevance."""
from pathlib import Path
import re,subprocess,json,sys
from head_decode import BUILD,MODEL,quote


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2)


NUMBER=re.compile(r'(?<![\w.+-])[1-9][0-9]{0,2}(?![\w]|\.\d)')


def spans(text):
    for m in NUMBER.finditer(text):
        left=text[:m.start()].split('"""')[-1].split()[-6:]
        right=text[m.end():].split('"""')[0].split()[:5]
        window=' '.join(left+['0']+right)
        yield dict(value=m.group(),offset=len(text[:m.start()].encode()),window=window)


def train():
    from relation_capture import NAMES
    for i,(a,b) in enumerate(NAMES):
        k=12+i
        n=70+i
        for s in [
            f'Each of {k} bins holds {a} and {b}. Count the items. Record {n}.',
            f'Batch {n}. There are {k} trays with {a} on each and {b} outside.',
            f'We have {k} packs containing {a} each, and {b} extra. Reference {n}.',
            f'Order number {n} lists {k} bags with {a} and {b} per bag.',
            f'Find the total for {k} carts of {a} and {b}. Ignore label {n}.',
            f'Station {n} has {k} shelves of {a} and {b}.',
            f'Multiply {a} by {k} and add {b}. Ticket {n}.',
            f'In room {n}, count {a} per set and {b} per set across {k} sets.',
            f'The price is {n} dollars. Return {a} plus {b}.',
            f'Subtract {n} from {a} and add {b}.',
            f'Return {a} modulo {n}.',
            f'Keep the first {n} items of {a}.']:
            for r in spans(s):
                yield dict(r,target=int(r['value']==str(k)))


def trace(folder,rows,prefix=''):
    folder.mkdir()
    save(folder/'spans.json',rows)
    lines=[prefix]+[r['window'] for r in rows]
    with (folder/'trace.bin').open('xb') as f:
        subprocess.run([BUILD/'slie-relationship-trace',MODEL],input='\n'.join(map(quote,lines)),text=True,stdout=f,check=True,timeout=500)
        assert f.tell()==len(rows)*72*896*4


if __name__=='__main__':
    trace(Path(sys.argv[1])/'train',list(train()))
