"""Check Metal profile attribution against public SSE and private controller traces."""
from collections import Counter
from unittest.mock import patch
import audit_rollout_http as http
import audit_rollout_connections as connections
from mixed_final_http import RATE,TOTAL,check


def profile(data):
    private={}
    ids=set()
    for tick,key,*_ in data["private"]:
        check(tick not in private and 0<=tick<len(data["ticks"]),"bad private dispatch")
        private[tick]=key not in ids
        ids.add(key)
    seen=set()
    result=Counter()
    for index,(tick,sample) in enumerate(zip(data["ticks"],data["samples"],strict=True)):
        begin,end,events,_=tick
        commands,gpu,missing,first,count=sample
        new=sum(e[0] not in seen for e in events)
        seen.update(e[0] for e in events)
        check(count==len(events)+int(index in private) and first==new+int(private.get(index,False)),
              "public/private profile mismatch")
        check(missing==0 and commands>=1 and gpu>0,"missing GPU samples")
        result["gpu_ns"]+=gpu
        result["commands"]+=commands
        result["wall_ns"]+=end-begin
        if first:
            result["with_prompt_ns"]+=end-begin
        # Exclude probe rows from the grouping assertion. All public prompts
        # have 26 private tokens and each decoder contributes one position.
        decode=count-new
        if index not in private and new and decode>=4 and new*26+decode<=256:
            check(commands==(1 if data["build"] else 2),"wrong mixed dispatch count")
            result["eligible"]+=1
            result["eligible_ns"]+=end-begin
    check(result["eligible"]>0 and len(seen)==len(data["requests"]),"missing qualifying traffic")
    return {k.replace("_ns","_ms"):round(v/1e6,2) if k.endswith("_ns") else v
                               for k,v in result.items()}


def audit(ref,data):
    with (patch.object(http,"RATE",RATE),patch.object(http,"TOTAL",TOTAL),
          patch.object(connections,"TOTAL",TOTAL)):
        check(all(r["usage"]["prompt_tokens"]-ref["length"]==26 for r in data["clients"]),
              "changed prompt shape")
        return {**http.audit(ref,data),**connections.summarize(data),**profile(data)}
