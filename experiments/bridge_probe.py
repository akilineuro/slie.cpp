"""Locate the red prior on previously reported direct answers."""
from seal_trace import AGENTS,GUILDS,SEALS,ROOT as SEAL,BASE,PREFIX,tokenize,json,np,subprocess,Path
from context_neurons import weights,normalized

ROOT=Path('runs/bridge-01')
PARENT=SEAL/'projected'


def capture(model,pairs):
    lines=[]
    for prefix in ([],PREFIX):
        lines.append(' '.join(map(str,[len(prefix),*prefix,len(pairs)])))
        lines.extend(' '.join(map(str,[len(x),*x,len(y),*y])) for x,y in pairs)
    data=subprocess.check_output([ROOT/'capture',model,'--last-two'],input=('\n'.join(lines)+'\n').encode())
    return np.frombuffer(data,'<f4').reshape(2,-1,5,896)


def probe():
    bank=json.loads((PARENT/'answers.json').read_text())['blind']
    cases=[r for r in bank['new'][0] if r['group']=='direct_held']
    red=tokenize([' Red'])[0][0]
    expected=[t for t, in tokenize([' '+r['expected'] for r in cases])]
    pairs=[(x,[]) for x in tokenize([r['prompt'] for r in cases])]
    units=np.load(PARENT/'neurons.npz')
    head=weights('output.weight').reshape(-1,896)
    trace={}
    for name,model in [('base',BASE),('parent',PARENT/'context.gguf')]:
        t=capture(model,pairs)
        gate=normalized(t[:,:,3].reshape(-1,896),weights('blk.23.ffn_norm.weight'))@units['gate'][:19].T
        targets=[list(units['tokens']).index(t) for t in expected]*2
        g=gate[np.arange(len(targets)),targets]
        scores=normalized(t[:,:,-1].reshape(-1,896),weights('output_norm.weight'))@head.T
        winners=scores.argmax(1)
        delta=scores[:,red]-scores[np.arange(len(winners)),expected*2]
        print(name,'red',int((winners==red).sum()),'gate',g.round(1),'lead',delta.round(2))
        trace[name]=dict(red=red,expected=expected,winners=winners.tolist(),gate=g.tolist(),delta=delta.tolist())
    (ROOT/'diagnosis.json').write_text(json.dumps(trace,indent=2))


if __name__=='__main__':
    probe()
