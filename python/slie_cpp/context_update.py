"""Opt-in per-token final-down updates for a trusted local Metal engine."""
from contextlib import contextmanager
import json
from pathlib import Path


def stage_context(engine,directory):
    """Load the policy and its pinned factors. No fallback to ungated inference."""
    root=Path(directory)
    policy=json.loads((root/'gate.json').read_text())
    paired=policy['format']=='slie-context-pair-v1'
    if not paired and policy['format']!='slie-context-v1':
        raise ValueError('unknown context gate')
    expected={'adapter','base','format','minimum','parent'}
    if paired:
        expected.add('paired_maximum')
    if set(policy)!=expected or not isinstance(policy['minimum'],list):
        raise ValueError('incomplete context policy')
    high=policy.get('paired_maximum')
    if paired and not isinstance(high,list):
        raise ValueError('missing upper bounds')
    path=root/'weights.slie'
    with path.open('rb') as f:
        header=f.read(120)
    if len(header)!=120 or header[24:56].hex()!=policy['base']:
        raise ValueError('context checkpoint mismatch')
    # Native loading checks the entire adapter digest, parent and actual GGUF.
    return engine._stage(path,policy['adapter'],policy['parent'],final_down=True,
                         minimum=policy['minimum'],paired_maximum=high)


@contextmanager
def context_update(engine,directory):
    """Yield a submit function for one pinned policy. Engine.submit stays on base.

    Consume results via engine.tick(). Leaving the block retires the version.
    Requests already accepted keep their pinned weights until completion.
    """
    version=stage_context(engine,directory)

    def submit(prompt,max_tokens=16,*,temperature=0,seed=42,special=False):
        return engine._submit(version,prompt,max_tokens,temperature=temperature,seed=seed,special=special)

    try:
        yield submit
    finally:
        engine._retire(version)
