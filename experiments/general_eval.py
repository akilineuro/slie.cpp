"""Frozen evaluation with free greedy decoding. Run from the repository root."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from general_cases import CHOICES, OPEN, CODE

ROOT = Path('runs/general-01')
MODELS = dict(original='models/qwen.gguf', balanced='runs/concepts-01/balanced.gguf',
              five='runs/five-01/student.gguf', meaning='runs/meaning-01/candidate.gguf',
              repair='runs/recovery-01/repair.gguf', guard='runs/chain-01/guard.gguf',
              steps='runs/steps-01/steps.gguf', roles='runs/roles-01/roles.gguf',
              operands='runs/operands-01/operands.gguf', rotation='runs/operands-01/rotation/operands.gguf',
              focused='runs/roles-01/focused/roles.gguf', chain='runs/chain-01/chain.gguf',
              principle='runs/concepts-01/principle.gguf')


def panel():
    for field, rows in CHOICES.items():
        for i, (question, correct, other) in enumerate(rows):
            for key, a, b in [('A', correct, other), ('B', other, correct)]:
                prompt = f'{question}\nA. {a}\nB. {b}\nAnswer with only the letter A or B.'
                yield ('choice', field, i, prompt, key)
    for field, rows in OPEN.items():
        for i, (question, answer) in enumerate(rows):
            yield ('short', field, i, question+'\nGive only the short answer, without explanation.', answer)
    for i, (signature, answer) in enumerate(CODE):
        yield ('source', 'code', i, signature+'\n    return', answer)


def score(kind, field, value, key):
    value = value.partition('\n')[0].strip()
    if kind == 'choice':
        return value == key
    if kind == 'source':
        def form(expr):
            return ast.dump(ast.parse(expr, mode='eval'))
        try:
            return form(value) in [form(x) for x in key.split('|')]
        except (SyntaxError, ValueError, RecursionError):
            return False
    value = value.rstrip('.').strip('`"\'')
    return any(value == x if field == 'code' else value.casefold() == x.casefold()
               for x in key.split('|'))


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs(lens=False):
    from retention_trace import tokenize
    DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    cases = list(panel())
    prefix = Path('runs/relations-01/prefix.txt').read_text()
    if lens:
        cases = [c for c in cases if c[0]=='choice' and c[2]==0]
    catalog, system, newline, assistant, a, b, *queries = tokenize([
        prefix, 'system\n'+DEFAULT_SYSTEM, '\n', 'assistant\n', 'A', 'B',
        *(p if k == 'source' else 'user\n'+p for k, _, _, p, _ in cases)])
    assert len(catalog) == 2048 and a == [32] and b == [33]
    start, end = [151644], [151645]
    lines = [] if lens else ['2 32 33']
    for context in [[], catalog]:
        lines.append(' '.join(map(str, [len(context), *context, len(cases)])))
        for (kind, *_), ids in zip(cases, queries, strict=True):
            if kind != 'source':
                ids = start+system+end+newline+start+ids+end+newline+start+assistant
            if lens:
                row = [len(ids)-1, *ids[:-1], 1, ids[-1], 32]
            else:
                row = [len(ids), *ids, 1 if kind == 'choice' else 24]
            lines.append(' '.join(map(str, row)))
    payload = '\n'.join(lines)+'\n'
    return cases, payload


def run(fp32=False, lens=False):
    cases, payload = inputs(lens)
    if lens:
        for name in ('original', 'meaning', 'operands', 'rotation'):
            with (ROOT/(name+'.lens')).open('w') as out:
                subprocess.run([ROOT/'lens', MODELS[name], '33'], input=payload,
                               text=True, stdout=out, check=True)
        return
    hashes = {k:digest(p) for k,p in MODELS.items()}
    manifest = json.dumps(dict(cases=cases, paths=MODELS, hashes=hashes,
                          prompts=hashlib.sha256(payload.encode()).hexdigest()), indent=2)
    lock = ROOT/'panel.json'
    if lock.exists() and lock.read_text() != manifest:
        raise ValueError('panel changed')
    lock.write_text(manifest)
    dest = ROOT/'fp32' if fp32 else ROOT
    dest.mkdir(exist_ok=True)
    for name, path in MODELS.items():
        if fp32 and name not in ('original', 'five', 'operands', 'rotation'):
            continue
        print(name, flush=True)
        subprocess.run([ROOT/'capture', path, dest/(name+'.bin'), dest/(name+'.txt'),
                        *(['fp32'] if fp32 else [])],
                       input=payload, text=True, check=True)
        assert digest(path) == hashes[name]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--lens', action='store_true')
    run(**vars(parser.parse_args()))
