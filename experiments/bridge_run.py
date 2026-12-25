"""Native greedy generation, without teacher answers or training components."""
from bridge_data import ROOT,PREFIX,PARENT,tokenize,json,subprocess,prior_inputs
import sys

if '--bounded' in sys.argv:
    ROOT=ROOT/'bounded'
if '--final' in sys.argv:
    ROOT=ROOT/'final'



def run(panel,name,path,lines):
    dest=ROOT/panel
    dest.mkdir(exist_ok=True)
    print(panel,name,flush=True)
    subprocess.run(['runs/general-01/capture',path,dest/(name+'.bin'),dest/(name+'.txt'),'fp32'],
                   input=lines,text=True,check=True)


def prompts(xs):
    lines=['2 32 33']
    for ctx in ([],PREFIX):
        lines.append(' '.join(map(str,[len(ctx),*ctx,len(xs)])))
        lines.extend(' '.join(map(str,[len(x),*x,20])) for x in xs)
    return '\n'.join(lines)+'\n'


def infer():
    panel=json.loads((ROOT/'panel.json').read_text())
    payload=prompts(tokenize([q[3] for q in panel]))
    for name in ('bridge','rotated','ablated','parent'):
        path=PARENT/'context.gguf' if name=='parent' else ROOT/(name+'.gguf')
        run('fresh',name,path,payload)


def retention():
    for p,_,xs in prior_inputs():
        lines=open('runs/knowledge-01/learned.input').read() if p=='old' else prompts(xs)
        run(p,'bridge',ROOT/'bridge.gguf',lines)


if __name__=='__main__':
    {'infer':infer,'retention':retention}[sys.argv[1]]()
