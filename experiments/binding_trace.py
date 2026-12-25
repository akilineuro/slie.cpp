"""Compare the intended guild, distractor and explicit facts at both native FFNs."""
from bridge_data import ROOT as BR, NEW, ASSIGN, capture, tokenize, normalized, weights, np, json, Path
from bridge_fit import quant

BASELINE=BR/'final'
ROOT=Path('runs/people-01')


def trace(folder,model,panel,label='stress'):
    tape=capture(model,[(x,[]) for x in tokenize([r[3] for r in panel])])
    tape.tofile(folder/(label+'_tape.bin'))
    fit=np.load(folder/'fit.npz' if folder!=ROOT else BASELINE/'fit.npz')
    x=normalized(tape[:,:,0].reshape(-1,896),weights('blk.22.ffn_norm.weight'))
    z=normalized(tape[:,:,3].reshape(-1,896),weights('blk.23.ffn_norm.weight'))
    a=(x@quant(1.5*fit['gate']+6*fit['bias']).T).reshape(2,len(panel),-1)
    b=(z@quant(fit['read']).T).reshape(2,len(panel),-1)
    stats=[]
    for m in range(2):
        for i,(kind,g,name,prompt,answer) in enumerate(panel):
            if label=='stress':
                other=ASSIGN[(NEW.index(name)+1)%len(NEW)]
            else:
                from binding_data import MEMBERS
                name=g
                g=dict(MEMBERS)[name]
                other=MEMBERS[MEMBERS.index((name,g))-1][1]
            def outcome(v):
                if v.max()<=0:
                    return 'inactive'
                if v.argmax()>=8:
                    from binding_data import LOCAL
                    return 'prompt:'+LOCAL[int(v.argmax())-8]
                return {g:'target',other:'distractor'}.get(int(v.argmax()),'other')
            stats.append(dict(mode=m,kind=kind,name=name,prompt=prompt,expected=answer,
                              writer=outcome(a[m,i]),reader=outcome(b[m,i]),
                              write=a[m,i].tolist(),read=b[m,i].tolist()))
        from collections import Counter
        for k in sorted(set(r[0] for r in panel)):
            rows=[r for r in stats if r['mode']==m and r['kind']==k]
            print(m,k,*(dict(Counter(r[key] for r in rows)) for key in ('writer','reader')))
    (folder/('trace.json' if label=='stress' else label+'_trace.json')).write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    import sys
    folder=ROOT/sys.argv[1] if len(sys.argv)>1 else ROOT
    model=(BASELINE if folder==ROOT else folder)/'bridge.gguf'
    if '--pairs' in sys.argv:
        rows=json.loads((ROOT/'panel.json').read_text())
        trace(folder,model,[r for r in rows if r[0] in ('two_facts','first','untrained')],'pairs')
    else:
        trace(folder,model,json.loads((BASELINE/'stress/panel.json').read_text()))
