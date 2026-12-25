"""Separate client connection waiting from the remaining HTTP path."""
from audit_rollout_http import check,p95,TOTAL


def summarize(data):
    starts={i:start for i,start,_,_ in data["requests"]}
    connections=data["connections"]
    check(len(connections)==len(starts)==len(data["clients"])==TOTAL,"incomplete connection records")
    waits=[]
    other=[]
    for i,client in enumerate(data["clients"]):
        origin,queued,acquired,sent=connections[str(i)]
        dispatch=starts[i]-client["sent"]
        check(origin==0 and 0<=sent<=dispatch,"upload clock")
        check((queued is None)==(acquired is None),"missing wait boundary")
        if queued is None:
            waits.append(0)
        else:
            check(0<=queued<=acquired<=sent,"invalid wait")
            waits.append(acquired-queued)
        other.append(dispatch-waits[-1])
    return dict(queued=sum(w>0 for w in waits),connection95=round(p95(waits)/1e6,2),
                remainder95=round(p95(other)/1e6,2))
