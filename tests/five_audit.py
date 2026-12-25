"""Cross-check case identities, export digests and offline decision tables."""
from five_data import read,root,prior,models,headers,sha256,Path,ops
from five_decode import panels
from html.parser import HTMLParser
import hashlib

class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.count=0
    def handle_starttag(self,tag,attrs):
        assert tag!='script'
        if tag=='table':
            self.count+=1

def audit():
    hashes={}
    for n,path in models.items():
        with path.open('rb') as f:
            hashes[n]=hashlib.file_digest(f,'sha256').hexdigest()
        if n=='base':
            assert hashes[n]=='1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32'
        else:
            audit=read(path.with_suffix('.manifest.json'))
            assert hashes[n]==audit['sha256']
            assert len(audit['changes'])==12 and audit['untouched']==279
    assert len(set(hashes.values()))==3
    scores=read(root/'scores.json')
    for tag in headers:
        for n in models:
            trace=read(root/f'{n}.{tag}.probe.json')
            assert len(trace['depth'])==24
            for layer in trace['depth'].values():
                assert [sum(r) for r in layer['confusion']]==[24]*5
                assert sum(r[i] for i,r in enumerate(layer['confusion']))==layer['correct']
        for panel,rows in panels().items():
            stats=scores['panels'][tag+'.'+panel]
            ids=set(stats['student']['ids'])
            for n in ['base','balanced']:
                old=set(stats[n]['ids'])
                delta=stats['student'][n]
                assert delta['lost']==sorted(old-ids) and delta['gained']==sorted(ids-old)
                assert delta['kept']==len(old&ids)
            if panel in ('test','five'):
                for n,row in stats.items():
                    for k,op in enumerate(ops):
                        assert sum(row['confusion'][k])*5==len(rows)
                        assert row['confusion'][k][k]==row['groups'][op]
                    assert row['sets']==sum(all(j in row['ids'] for j in range(i,i+5)) for i in range(0,len(rows),5))
    tables=Tables()
    tables.feed((root/'report.html').read_text())
    assert tables.count==6
    print('Passed SHA-256, 24-depth probes, 12 panels, paired transitions, confusion counts and HTML table checks.')

if __name__=='__main__':
    audit()
