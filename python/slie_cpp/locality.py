"""Bounded matching for synthetic two-argument Python completion probes.

A match is a routing hint. It never authenticates a user or authorizes a release.
"""
from dataclasses import dataclass
import hashlib
import keyword
import re


_HEADER = re.compile(
    r'def ([a-zA-Z_][a-zA-Z_0-9]{0,127})'
    r'\(([a-zA-Z_][a-zA-Z_0-9]{0,127}), ([a-zA-Z_][a-zA-Z_0-9]{0,127})\):\n'
    r'    """([ !#-\[\]-~]{1,1024})"""\n    return'
)


def contract_key(prompt):
    """Ignore only a valid function identifier. Reject extra code or formatting."""
    if type(prompt) is not str or len(prompt)>1500:
        return None
    match=_HEADER.fullmatch(prompt)
    if not match:
        return None
    name,left,right,rule=match.groups()
    if left==right or not rule.strip() or any(keyword.iskeyword(s) for s in (name,left,right)):
        return None
    return hashlib.sha256(prompt[match.end(1):].encode("ascii")).digest()


@dataclass(frozen=True, slots=True)
class ContractScope:
    """One immutable set of public contracts for one model, output head and scope."""
    model: str
    adapter: str
    scope: str
    keys: frozenset[bytes]

    def __post_init__(self):
        if (any(type(s) is not str or not re.fullmatch("[0-9a-f]{64}",s) for s in (self.model,self.adapter))
                or type(self.scope) is not str or not self.scope or len(self.scope)>256
                or type(self.keys) is not frozenset or len(self.keys)>4096
                or any(type(k) is not bytes or len(k)!=32 for k in self.keys)):
            raise ValueError("invalid contract scope")

    @classmethod
    def from_prompts(cls,model,adapter,scope,prompts):
        keys=set()
        for prompt in prompts:
            key=contract_key(prompt)
            if key is None or key in keys or len(keys)>=4096:
                raise ValueError("unsupported, duplicate or excessive contract")
            keys.add(key)
        return cls(model,adapter,scope,frozenset(keys))

    def supports(self,prompt,*,model,adapter,scope):
        return (model==self.model and adapter==self.adapter and scope==self.scope
                and contract_key(prompt) in self.keys)
