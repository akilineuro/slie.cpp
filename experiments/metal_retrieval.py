"""Synthetic shared Python constants. Generated text is compared as bytes, never run."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

FORMATS = {"fp32":24576, "bf16":12288, "int8":6912, "int4":4608}
LENGTHS = (512, 8192, 32704)
NAMES = ("red_fox blue_sparrow gold_finch silver_wolf green_fern calm_river bright_star small_pond "
         "cloud_peak maple_leaf cedar_tree ice_lake old_bridge dry_valley pine_hill sand_dune "
         "north_wind south_bay east_gate west_road quiet_beach deep_sea clear_sky winter_moon").split()
BANDS = ("early","middle","late")
COUNT = 3


def fixtures():
    rng = random.Random(7021)
    names = NAMES.copy()
    rng.shuffle(names)
    return [(name,str(number)) for name,number in zip(names,rng.sample(range(100,1000),len(names)))]


def make_prefix(length, encode):
    """Place the same three groups of constants at known token offsets."""
    pairs = fixtures()
    rows = ["".join(f"{k} = {v}\n" for k,v in pairs[i:i+8]) for i in (0,8,16)]
    text = "# Python constants\n"
    offsets = []
    rng = random.Random(3301)
    # All distractors have a fixed-width numeric index and value.
    for i,offset in enumerate((32,length//2,length-128,length)):
        tail = "# pad"
        extra = "\n" if i<3 else ""
        room = offset-len(encode(text+tail+extra))
        n = max(0,room//16-1)
        filler = "".join(f"item_{i}{j:04d} = {rng.randrange(10000,100000)}\n" for j in range(n))
        text += filler+tail
        padding = offset-len(encode(text+extra))
        if padding<0:
            raise ValueError("unexpected filler length")
        text += " x"*padding+extra
        if len(encode(text))!=offset:
            raise ValueError("incorrect prefix placement")
        if i<3:
            offsets.append(offset)
            text += rows[i]
    return text,offsets


def queries(prefix):
    return [prefix+"\nassert "+name+" == " for name,_ in fixtures()]


def batch(engine, prompts, length):
    start = time.perf_counter()
    jobs = {engine.submit(p,COUNT):i for i,p in enumerate(prompts)}
    submitted = time.perf_counter()
    outputs = [bytearray() for _ in prompts]
    ticks = []
    for step in range(COUNT):
        events = engine.tick()
        ticks.append((time.perf_counter()-submitted)*1000)
        if not step:
            peak = engine.stats()
        for event in events:
            i = jobs[event.id]
            if not length < event.prompt_tokens <= length+64-COUNT or event.generated!=step+1:
                raise RuntimeError("unexpected prompt or generation position")
            outputs[i].extend(event.piece)
            if event.finish:
                del jobs[event.id]
        if not jobs:
            break
    stats = engine.stats()
    if (jobs or peak["peak_active"]<len(prompts) or stats["resident"]!=length
            or stats["reserved"]!=length or stats["queued"] or stats["active"]):
        raise RuntimeError("burst failed to drain")
    return [b.hex() for b in outputs],dict(submit_ms=(submitted-start)*1000,ticks_ms=ticks,
                                          first_tick_resident=peak["resident"])


def score(outputs):
    if len(outputs)!=len(NAMES):
        raise ValueError("missing outputs")
    matches = [bytes.fromhex(piece)==target.encode() for piece,(_,target) in zip(outputs,fixtures())]
    return {label:sum(matches[i*8:i*8+8]) for i,label in enumerate(BANDS)}


def run(model, length, prefix, fmt):
    slots = length+64*len(NAMES)
    cost = FORMATS[fmt]
    prompts = queries(prefix)
    before = time.perf_counter()
    with Engine(model,backend="metal",slots=slots,kv_bytes=slots*cost,kv_format=fmt,
                concurrency=len(prompts),public_prefix=prefix) as engine:
        setup = time.perf_counter()-before
        stats = engine.stats()
        if stats["resident"]!=length or stats["capacity"]!=slots or stats["bytes_per_token"]!=cost:
            raise RuntimeError("unexpected capacity")
        outputs,timing = batch(engine,prompts,length)
        burst = engine.stats()
        if burst["hits"]!=len(prompts)*length or burst["peak_active"]!=len(prompts):
            raise RuntimeError("missing public prefix hits")
        for i in reversed(range(len(prompts))):
            one,_ = batch(engine,[prompts[i]],length)
            if one!=[outputs[i]]:
                raise RuntimeError(f"batch parity failure on prompt {i}")
        if engine.stats()["hits"]!=2*len(prompts)*length:
            raise RuntimeError("missing serial hits")
        return dict(length=length,kv_format=fmt,setup_seconds=setup,arena_bytes=slots*cost,
                    outputs_hex=outputs,correct=score(outputs),burst=burst,**timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--cli",type=Path,default=Path("build/slie"))
    parser.add_argument("--lengths",type=int,nargs="+",choices=LENGTHS,default=LENGTHS)
    parser.add_argument("--formats",nargs="+",choices=list(FORMATS),default=list(FORMATS))
    args = parser.parse_args()
    def encode(text):
        return list(map(int,subprocess.check_output([args.cli,"tokenize",args.model,text],timeout=60).split()))
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="retrieval-",dir="runs"))
    print(directory,flush=True)
    with args.model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    protocol = dict(model_sha256=digest,keys=fixtures(),formats=args.formats,lengths=args.lengths,
                    max_tokens=COUNT,criterion="exact three-byte match",prefixes={})
    prefixes = {}
    for length in args.lengths:
        prefix,offsets = make_prefix(length,encode)
        prefixes[length] = prefix
        protocol["prefixes"][length] = dict(offsets=offsets,sha256=hashlib.sha256(prefix.encode()).hexdigest())
    (directory/"protocol.json").write_text(json.dumps(protocol,indent=2))
    for length in args.lengths:
        for fmt in args.formats:
            result = run(args.model,length,prefixes[length],fmt)
            (directory/f"{length}-{fmt}.json").write_text(json.dumps(result,indent=2))
            print(length,fmt,result["correct"],round(result["setup_seconds"],2),flush=True)


if __name__=="__main__":
    main()
