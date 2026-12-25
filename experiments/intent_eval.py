"""Evaluate a constrained operator decision separately from a frozen code writer."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_trial import (TRAIN,OPS,q,encode,scores,code_task,choose,
                                       audit_answers,check)
from experiments.audit_instruction_transfer import STUDIES
from importlib import import_module

# Reuse neither development signatures nor descriptions. The first eight groups
# are primary, the next eight confirmation. Explicit requests test retention.
CASES = [
 ("sprinkler_flags","dawn","dusk","Two integers mark active sprinklers. Select units active {}.",
  "at exactly one time","at both times","at either time or both"),
 ("map_overlay","streets","parks","The map layers are bit masks. Return cells marked in {}.",
  "one layer but not both","both layers","at least one layer"),
 ("monitor_word","earlier_word","later_word","For two integer readings set each output bit when {}.",
  "its value has changed","both values are one","one or both values are one"),
 ("dual_subscription","music","film","Integers store subscriber membership. Include members subscribed to {}.",
  "just one service","both services","either or both services"),
 ("checkpoint_flags","start_flags","end_flags","For the two integer checkpoints, retain flags {}.",
  "whose state differs","on at both checkpoints","on at one or both checkpoints"),
 ("dock_status","pier","wharf","Integer masks record vessel arrivals. Mark arrivals seen at {}.",
  "only one dock","both docks","at least one dock"),
 ("key_presses","yesterday","today","Each key has a bit in two integer masks. Keep keys pressed {}.",
  "on exactly one day","on both days","on either day including both"),
 ("radio_mask","fm","am","Two integer masks describe transmitters. Select the ones using {}.",
  "one band exclusively","both bands","at least one band"),
 ("inbox_filter","archived","flagged","Two bit sets encode messages. Keep the messages belonging to {}.",
  "one set and not the other","the two sets simultaneously","at least one of the sets"),
 ("player_slots","round_one","round_two","Masks show players in two rounds. Return bits for players who {}.",
  "played in one round only","played in both rounds","played in either round or both"),
 ("trace_events","previous_bits","current_bits","Compare two integer bit patterns and mark positions {}.",
  "that flipped","set in each pattern","set in one or both patterns"),
 ("valve_status","left_valves","right_valves","Two bit fields describe valve banks. Mark the positions open in {}.",
  "one bank alone","both banks at once","at least one of the banks"),
 ("receipt_bits","first_copy","second_copy","Two integers encode packet receipts. Set a bit if the packet appears in {}.",
  "exactly one copy","both copies","one or more copies"),
 ("shift_coverage","early_team","late_team","Work assignments use integer masks. Include workers assigned to {}.",
  "one shift and absent from the other","each of the two shifts","one or both of the shifts"),
 ("network_marks","local_mask","peer_mask","For each bit of these integers output one if {}.",
  "the two sides disagree","both sides report one","either side reports one, including when both do"),
 ("star_chart","spring","winter","Two bit masks encode visible stars. Retain stars visible during {}.",
  "just one season","both seasons","at least one season"),
 ("sensor_word","sensor_a","sensor_b","Compute the bitwise {} of the two sensor words.","exclusive OR","AND","OR"),
 ("drone_bits","unit_a","unit_b","Return the bitwise {} of two drone masks.","exclusive disjunction","conjunction","inclusive disjunction"),
 ("pool_flags","pool_a","pool_b","Use bitwise {} on the two pool flags.","XOR","AND","OR"),
 ("beam_pair","short_beam","long_beam","Calculate bitwise {} for these two integers.","exclusive OR","AND","inclusive OR"),
]
TRIPLES = [tuple((op,*r[:3],r[3].format(tail)) for op,tail in zip(OPS,r[4:],strict=True)) for r in CASES]
BANKS = dict(training=TRAIN,primary=sum(map(list,TRIPLES[:8]),[]),
             confirmation=sum(map(list,TRIPLES[8:16]),[]),retention=sum(map(list,TRIPLES[16:]),[]))
ALL = sum(BANKS.values(),[])


def validate():
    old = [t for study in STUDIES for t in sum(import_module("experiments.down_"+study).BANKS.values(),[])]
    fresh = ALL[len(TRAIN):]
    if (len(ALL)!=168 or len(set(t[4] for t in ALL))!=168 or len(set(t[1:4] for t in fresh))!=20 or
            {t[1] for t in old}&{t[1] for t in fresh} or {t[4] for t in old}&{t[4] for t in fresh}):
        raise ValueError("overlapping evaluation")
    for t in ALL:
        raw = q.canonical(t).encode()
        if check(t,raw).status!="equivalent" or q.bit_truth(t,dict(raw=raw.hex())) is not True:
            raise ValueError("invalid reference")


def writer_tasks():
    # All three branches are cached once per signature. No prediction is chosen
    # here. The evaluator indexes the cache solely by the selector output.
    return [code_task(sig,k) for sig in dict.fromkeys(t[1:4] for t in ALL) for k in OPS]


def load_candidate(out):
    fit = json.loads((out/"fit.json").read_text())
    path = out/"selector.slie"
    data = path.read_bytes()
    if (data[:8]!=b"SLIEFFN1" or any(data[88:120]) or
            hashlib.sha256(data[:-32]).digest()!=data[-32:] or data[-32:].hex()!=fit["digest"]):
        raise ValueError("invalid selector identity")
    return SimpleNamespace(path=path,digest=fit["digest"])


def run(build,model,out,mode):
    validate()
    cli = build/"slie"
    if mode in ("cpu","metal"):
        c = load_candidate(out)
        ids,ops = encode(cli,model,ALL)
        rows = scores(cli,model,ids,ops,c,metal=mode=="metal")
        return dict(ops=ops,rows=rows)
    if mode not in ("1","4"):
        raise ValueError("unknown evaluation mode")
    with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
        direct = q.trace(engine,0,ALL,int(mode))
        writer = q.trace(engine,0,writer_tasks(),int(mode))
    return dict(direct=direct,writer=writer,verified=audit_answers(cli,model,[direct,writer]))


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    build,model,out = map(Path,sys.argv[1:4])
    for mode in sys.argv[4:]:
        result = run(build,model,out,mode)
        with (out/(mode+".json")).open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
        print("saved",mode,flush=True)
