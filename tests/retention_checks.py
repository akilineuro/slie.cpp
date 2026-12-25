"""Validate diagnostic token alignment and summarize paired pass transitions."""
from retention_eval import root,source,read,Path
from reuse_score import flag
import json

def check():
    summary={}
    probes=read(root/'probes.json')
    for name in ('start','example4','example5','skill4','skill5','lock2048','random2048','lockQ4096','lockQC10000','randomQC10000'):
        directory=source if name in ('start','example4','example5','skill4','skill5') else root
        lines=(root/(name+'.log')).read_text().splitlines()
        for p,row in zip(probes,lines,strict=True):
            i,winner,*_=row.split()
            assert int(i)==p['index']
            ids=read(directory/(name+'.'+p['tag']+'.json'))[int(i)]['ids']
            j=len(p['common'])
            assert ids[:j]==p['common']
            if int(winner)!=ids[j]:
                print('Diagnostic differs from generation',name,i,winner,ids[j])
    for fresh in (False,True):
        tasks=read(root/'fresh.json' if fresh else source/'test.json')
        assert len(tasks)==(64 if fresh else 214)
        if not fresh:
            assert [t['text'] for t in tasks]==read(source/'prompts.json')
        for tag in ('plain','catalog'):
            def passed(name):
                directory=source if not fresh and name in ('start','example5') else root
                answers=read(directory/(('fresh.' if fresh else '')+name+'.'+tag+'.json'))
                return {i for i,(t,r) in enumerate(zip(tasks,answers,strict=True)) if flag(t,r)}
            before=passed('start')
            trained=passed('example5')
            final=passed('lockQC10000')
            for skill in sorted({t['skill'] for t in tasks}):
                group={i for i,t in enumerate(tasks) if t['skill']==skill}
                summary[f"{'fresh' if fresh else 'original'}.{tag}.{skill}"]=dict(
                    n=len(group),guard=len(before&group),trained=len(trained&group),final=len(final&group),
                    lost_guard=sorted((before-final)&group),lost_trained=sorted((trained-final)&group),
                    gained_trained=sorted((final-trained)&group))
            if not fresh:
                targets={p['index'] for p in probes if p['tag']==tag}
                assert targets <= (before-trained)&final
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    for k,v in summary.items():
        print(k,v['guard'],v['trained'],v['final'],v['lost_guard'],v['lost_trained'],v['gained_trained'])

if __name__=='__main__':
    check()
