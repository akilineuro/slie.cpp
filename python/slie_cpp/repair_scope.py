"""Exact, bounded allowlist for isolated greedy repair experiments."""
from dataclasses import dataclass
from hashlib import sha256
import re


def _key(text):
    if type(text) is not str or not 0<len(text)<=65536 or "\0" in text:
        raise ValueError("invalid repair prompt")
    return sha256(text.encode("utf-8")).digest()


@dataclass(frozen=True,slots=True)
class RepairScope:
    checkpoint: str
    parent: str
    repair: str
    kv_format: str
    keys: frozenset[bytes]

    def __post_init__(self):
        if (any(type(s) is not str or not re.fullmatch("[0-9a-f]{64}",s)
                for s in (self.checkpoint,self.parent,self.repair))
                or self.parent==self.repair or type(self.kv_format) is not str or
                self.kv_format not in ("fp32","bf16","int8","int4","fp8_e4m3fn")
                or type(self.keys) is not frozenset or not 1<=len(self.keys)<=256
                or any(type(k) is not bytes or len(k)!=32 for k in self.keys)):
            raise ValueError("invalid repair scope")

    @classmethod
    def verified(cls,checkpoint,parent,repair,kv_format,prompts):
        """Caller must independently verify each failure and replacement first."""
        if type(prompts) is not tuple or not 1<=len(prompts)<=256:
            raise ValueError("expected verified prompt tuple")
        keys=frozenset(map(_key,prompts))
        if len(keys)!=len(prompts):
            raise ValueError("duplicate repair prompt")
        return cls(checkpoint,parent,repair,kv_format,keys)

    def matches(self,prompt,*,checkpoint,parent,repair,kv_format):
        if (any(type(v) is not str for v in (checkpoint,parent,repair,kv_format)) or
                (checkpoint,parent,repair,kv_format)!=(self.checkpoint,self.parent,self.repair,self.kv_format)):
            return False
        try:
            return _key(prompt) in self.keys
        except ValueError:
            return False
