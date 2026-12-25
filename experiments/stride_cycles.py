"""Bounded local admission across repeating arrival ramps and private fits."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import json
import os
from pathlib import Path
from queue import Queue, Full
import resource
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter_ns as clock

import stride_load as load
import stride_threads as threads
from stride_load import r,check,retries,examples,mixed,slice_screen,ARMS,REF

SECOND = 10**9
WINDOW = ((12,20),(10,40),(10,16))
CYCLES = 3
CAP = 16


def arrivals():
    start = 0
    for cycle in range(CYCLES):
        for seconds,rate in WINDOW:
            for i in range(seconds*rate):
                yield start+(i//8)*8*SECOND//rate,cycle,rate
            start += seconds*SECOND


class Inbox(Queue):
    """Record admission and removal under the queue mutex, excluding sentinel."""
    def __init__(self,limit):
        super().__init__(limit)
        self.ids = []
        self.events = []
        self.removed = 0

    def offer(self,index,prompt):
        with self.not_full:
            if self._qsize()>=self.maxsize:
                self.events.append((clock(),"reject",index))
                return
            self.ids.append(index)
            self.events.append((clock(),"admit",index))
            self._put(prompt)
            self.unfinished_tasks += 1
            self.not_empty.notify()

    def _get(self):
        text = super()._get()
        if text is not None:
            self.events.append((clock(),"take",self.ids[self.removed]))
            self.removed += 1
        return text


def resident_reader():
    # Darwin PROC_PIDTASKINFO, second uint64_t is pti_resident_size.
    proc = c.CDLL("/usr/lib/libproc.dylib").proc_pidinfo
    proc.argtypes = [c.c_int,c.c_int,c.c_uint64,c.c_void_p,c.c_int]
    buf = (c.c_uint64*32)()
    def current():
        check(proc(os.getpid(),4,0,buf,c.sizeof(buf))>=16 and buf[1]>0,"missing task info")
        return buf[1]
    return current


def manifest():
    prior,body = load.spec()
    return dict(inputs=prior,driver=r.t.digest(__file__),trainer=r.t.digest(threads.__file__),
                arrivals=list(map(list,arrivals())),cap=CAP,worker_threads=2),body


def measure(out,training,body):
    schedule = list(arrivals())
    tasks = list(mixed.tasks())
    prompts = [t[-1] for t in tasks]
    probes = list(map(examples,tasks))
    inbox = Inbox(CAP)
    stop = Event()
    resident = resident_reader()
    def task(i):
        return (inbox.ids[i]*37)%96
    def verify(i,line):
        k = task(i)
        status = slice_screen.screen(*tasks[k][2:4],line,probes[k])
        return dict(match="pass",wrong="fail",unsupported="unknown")[status]

    def produce():
        for index,(offset,_,_) in enumerate(schedule):
            if stop.wait(max(0,start+offset-clock())/SECOND):
                return
            inbox.offer(index,prompts[(index*37)%96])
        while not stop.is_set():
            try:
                inbox.put(None,timeout=0.1)
                return
            except Full:
                continue

    def fits():
        results = []
        for i in range(CYCLES):
            due = start+(i*sum(d for d,_ in WINDOW)+2)*SECOND
            if stop.wait(max(0,due-clock())/SECOND):
                break
            folder = out/str(i)
            folder.mkdir(mode=0o700)
            info = threads.fit(2,folder,17,body)
            info["rss_high"] = load.rss(resource.RUSAGE_CHILDREN)
            results.append(info)
            print("fit",i,flush=True)
        return results

    with r.c.Engine(r.MODEL,backend="metal",slots=2048,concurrency=16) as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
        data = ARMS[101].read_bytes()
        slot = engine._stage(ARMS[101],data[-32:].hex(),data[88:120].hex(),final_down=True)
        try:
            list(retries.first_lines(engine,prompts[:16],width=16))
            before = engine.stats()
            tick = engine.tick
            with (out/"samples").open("x") as samples,(out/"rows").open("x") as rows:
                def observed():
                    events = tick()
                    state = engine.stats()
                    print(clock(),state["active"],state["queued"],state["reserved"],state["resident"],
                          resident(),load.rss(),file=samples)
                    return events
                engine.tick = observed
                with ThreadPoolExecutor(max_workers=1) as pool:
                    start = clock()+100_000_000
                    job = pool.submit(fits) if training else None
                    producer = Thread(target=produce)
                    producer.start()
                    try:
                        for row in retries.first_lines(engine,inbox,width=16,verify=verify,
                                alternative=lambda i:(slot,prompts[task(i)]),reuse_prompt=True):
                            end = clock()
                            rec = dict(i=task(row.index),accepted=row.accepted,line=row.line.hex(),
                                attempts=[[a.raw.hex(),a.tokens,a.prompt_tokens,a.cached_tokens] for a in row.attempts])
                            print(json.dumps([inbox.ids[row.index],row.initial.submitted_ns,end,rec]),file=rows)
                        check(inbox.empty() and not inbox.unfinished_tasks,"queue drain")
                        jobs = job.result() if job else []
                    finally:
                        stop.set()
                        producer.join()
            load.residual.save(out,"result",dict(start=start,events=inbox.events,jobs=jobs,
                                                before=before,after=engine.stats(),rss=resident()))
        finally:
            check(engine._retire(slot),"retire")


def run(root):
    check(sys.platform=="darwin" and os.environ["SLIE_THREADS"]=="4","environment")
    if len(sys.argv)==3:
        out = root/sys.argv[2]
        out.mkdir(mode=0o700)
        measure(out,sys.argv[2]=="fit",(root/"payload").read_bytes())
        return
    spec,body = manifest()
    root.mkdir(mode=0o700,exist_ok=False)
    load.residual.save(root,"plan",spec)
    (root/"payload").write_bytes(body)
    for mode in ("fit","control"):
        subprocess.run([sys.executable,__file__,root,mode],check=True,timeout=420)
        print(mode,"complete",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
