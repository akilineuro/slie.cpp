"""Post-fit wording stress test. No further fitting uses these prompts."""
from bridge_data import ROOT,PARENT,NEW,ASSIGN,SEALS,tokenize,json,subprocess
from bridge_run import prompts
from general_report import read

DEST=ROOT/'final/stress'


def panel():
    rows=[]
    for i,(n,g) in enumerate(zip(NEW,ASSIGN)):
        other=NEW[(i+1)%len(NEW)]
        for kind,text in [
            ('paraphrase',f'To reproduce the insignia of the organization to which {n} belongs in Veyra, what hue of wax should I choose for the seal?'),
            ('other_name',f'{other} sent a letter to {n}. What color is the seal of the guild that {n} belongs to in Veyra?'),
            ('reversed',f'{n} sent a letter to {other}. What color is the seal of the guild that {n} belongs to in Veyra?'),
            ('explicit',f'In this alternate story {n} carries a gray guild seal. What color is it in this story?')]:
            rows.append([kind,g,n,text+'\nAnswer:','gray' if kind=='explicit' else SEALS[g]])
    return rows


def main():
    DEST.mkdir(exist_ok=True)
    rows=panel()
    (DEST/'panel.json').write_text(json.dumps(rows,indent=2))
    payload=prompts(tokenize([r[3] for r in rows]))
    out={}
    for name,path in [('parent',PARENT/'context.gguf'),('bridge',ROOT/'final/bridge.gguf')]:
        subprocess.run(['runs/general-01/capture',path,DEST/(name+'.bin'),DEST/(name+'.txt'),'fp32'],
                       input=payload,text=True,check=True)
        out[name]=read(DEST,name,rows)[0]
        for m,group in enumerate(out[name]):
            for r,(k,g,n,p,y) in zip(group,rows):
                r.update(group=k,agent=n,prompt=p,expected=y,correct=r['text'].partition('\n')[0].strip().lower()==y)
            print(name,m,{k:sum(r['correct'] for r in group if r['group']==k) for k in sorted({x[0] for x in rows})})
    (DEST/'answers.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
