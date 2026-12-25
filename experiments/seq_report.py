"""First-answer dashboard for sequential retention. Run only after decoding."""
from seq_score import root,read,line,score,skills
from html import escape
import ast,json

refs=['side ** 2|side * side','values[-1]|values[len(values)-1]','values[0]','text == text[::-1]',
      'text.startswith(prefix)','s[::-1]','text.lower()','a % b == 0','abs(x)|x if x >= 0 else -x',
      'min(seq)','sum(seq)','len(seq)','sorted(xs)','(f - 32) * 5 / 9|(f - 32) * 5.0 / 9.0',
      '(a + b) / 2','(left + right) / 2','w * h|h * w','2 * (w + h)|(w + h) * 2',
      'num + 1|1 + num','2 * num|num * 2']


def matches(t,s):
    from bake_heads_skills import PROMPTS
    i=[f'def {f}:\n    """{doc}"""\n    return' for f,doc in PROMPTS].index(t['text'])
    def tree(expr):
        return ast.dump(ast.parse(expr.strip(),mode='eval'))
    try:
        return tree(s) in [tree(x) for x in refs[i].split('|')]
    except (SyntaxError,ValueError):
        return False


def report():
    tasks=read('test.json')
    results=read('scores.json')
    modes=['guard','free','random','wide']
    parts=[]
    totals={}
    for tag in ['plain','catalog']:
        names=['base']+[m+str(j) for m in modes for j in [1,2,3]]
        data={n:read(f'{n}.{tag}.json') for n in names}
        parts.append(f'<h2>{tag.title()}</h2><table><tr><th>Checkpoint<th>Quantity /32<th>Slicing /32<th>Cycle /32<th>Controls /32<th>Books /2<th>Python matches /20<th>Base losses<th>Learned then missed</tr>')
        for n in names:
            key=n+'.'+tag
            d=results[key]
            extra=[]
            for i,(t,r) in enumerate(zip(tasks,data[n],strict=True)):
                if t['skill']=='python' and not matches(t,line(r)):
                    extra.append(i)
            forgotten=sum(map(len,d.get('forgotten',{}).values())) if n!='base' else '–'
            totals[key]=dict(passed=sum(d['counts'].values()),lost=len(d['lost_base']),missed_python=extra,forgotten=forgotten)
            parts.append(f'<tr><td>{n}'+''.join(f'<td>{d["counts"][s]}' for s in skills)+f'<td>{20-len(extra)}<td>{len(d["lost_base"])}<td>{forgotten}</tr>')
            print(key,*d['counts'].values(),totals[key])
        parts.append('</table>')
        for m in modes:
            cols=['base']+[n for n in names if n.startswith(m)]
            parts.append(f'<details><summary>{m} · first answers</summary><table><tr><th>Prompt'+''.join('<th>'+n for n in cols)+'</tr>')
            for i,t in enumerate(tasks):
                cells=[]
                for n in cols:
                    key=n+'.'+tag
                    s=line(data[n][i])
                    ok=results[key]['flags'][i]
                    status=('match' if matches(t,s) else 'other') if ok is None else ('pass' if ok else 'miss')
                    cells.append(f'<td class="{status}">{escape(s)}')
                parts.append('<tr><td>'+escape(t['text'])+''.join(cells)+'</tr>')
            parts.append('</table></details>')
    html="""<!doctype html><meta charset=utf-8><title>SLIE.cpp | Three consecutive skills</title>
<style>body{max-width:1180px;margin:4% auto;width:94%;font:16px/1.5 system-ui;color:#20374a}table{width:100%;border-collapse:collapse;margin:14px 0}th,td{padding:7px;text-align:left;border-bottom:1px solid #dde5e7}th{background:#183851;color:white}details td{font:13px monospace;white-space:pre-wrap;overflow-wrap:anywhere}details table{table-layout:fixed}.pass,.match{background:#e1f8eb}.miss{background:#ffe9df}.other{background:#fff4ca}summary{cursor:pointer;color:#126d83;margin:10px 0}</style>
<h1>SLIE.cpp · Three consecutive skills</h1>
<p>One original GGUF. Every stage changes attention weights, then a new process generates a single first answer. The shared catalog repeats the same prompts at each stage.</p>
<p>Guard freezes sensitive weights before each stage. Free uses unrestricted updates. Random freezes the same count per matrix. Wide is a follow-up with broader calibration and rehearsal informed by earlier errors. Stages 1, 2 and 3 teach quantities, slices and cyclic indices respectively.</p>
<p>Base losses count previously correct answers missed across 130 scored prompts. Learned then missed counts failures on prior skills compared with their own teaching stage. The separate 20 Python examples use a short list of accepted syntax trees. Yellow indicates an unrecognized expression to inspect. Red indicates failure under the bounded task scorer.</p>"""
    if (root/'heads.json').exists():
        parts.append('<h2>Protected coordinates by head</h2><p>Each head slice has 57,344 entries. Query and output have 14 heads, and value has two shared groups. Counts show the cumulative mask. A high count measures sensitivity on calibration examples.</p>')
        for stage,rows in read('heads.json').items():
            parts.append(f'<details><summary>Before stage {stage} · ranked by lock count</summary><table><tr><th>Tensor<th>Head or group<th>Locked<th>Share</tr>')
            parts.extend(f"<tr><td>{escape(x['matrix'])}<td>{x['head']}<td>{x['locked']:,}<td>{x['locked']/x['size']:.1%}</tr>" for x in rows)
            parts.append('</table></details>')
    (root/'report.html').write_text(html+''.join(parts))
    (root/'summary.json').write_text(json.dumps(totals,indent=2))


if __name__=='__main__':
    score()
    report()
