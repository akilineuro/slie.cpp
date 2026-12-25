"""One local attempt with declared field minima, full-line supervision and no approval."""
from pathlib import Path
import sys
import time
from experiments.ancestor_trial import tokenize, HEADER
from experiments.paired_worker import BoundedWorker, FACTOR_BYTES
from experiments.routing_compare import prepare_panel, run_arm
from experiments.window_source import ORIGINAL, MODEL, BUILD, canonical, read, sha
from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.evaluation.verified_changes import LineEvidence
from slie_cpp.planning_guards import PlanningBank
from slie_cpp.verified_planning import VerifiedPlanning
from slie_cpp.guard_audit import scores


def examples():
    # Synthetic registry. Verify the lookup independently by reverse indexing.
    registry = {"nacre":"6","russet":"8"}
    positions = (None,None,None,None,None,None,"nacre",None,"russet")
    training, transfer = [], []
    for name,code in registry.items():
        if positions.index(name)!=int(code):
            raise ValueError("registry disagreement")
        training.append((f">>> print(shelf['{name}'])\n",code))
        transfer.extend([(f">>> print(shelf.get('{name}'))\n",code),
                         (f">>> item = '{name}'\n>>> print(shelf[item])\n",code)])
    planning, retention = [], []
    for i,(a,b) in enumerate(((62,38),(45,71),(84,39),(53,76),(86,41),(34,69))):
        for label,expr,target,check in (
            ("minimum",f"min({a}, {b})",min(a,b),sorted((a,b))[0]),
            ("maximum",f"max({a}, {b})",max(a,b),sorted((a,b))[-1]),
            ("lookup",f"[{a}, {b}][{i%2}]",[a,b][i%2],b if i%2 else a)):
            if target!=check:
                raise ValueError("key mismatch")
            prompt = f">>> print(73)\n73\n>>> print({expr})\n"
            if i<4:
                planning.append((label,prompt,str(target)))
            else:
                retention.append(("python",prompt,str(target)))
    return training,transfer,planning,retention


def setup():
    training,transfer,planning,retention = examples()
    design,panel,_,_,_,_,independent = prepare_panel(training,transfer,extra_retention=retention)
    cal = Calibration(MODEL,tuple(p for _,p,_ in planning),HEADER,continuation=Continuation(6,"line"))
    enc = cal.encode(MODEL,BUILD)
    design.update(arms=["verified"],planning=planning,inputs=cal.input_id(enc),guard_budget=6,
                  factor_bytes=FACTOR_BYTES,guards=[(">>> print(5)\n5\n>>> print(0)\n","0")],
                  rule="One native aligned fit with confidence restoration and all fields required. "
                       "Require complete acquisition and transfer in both contexts, no retention losses "
                       "and all worker gates. Offline only. No retries.")
    for key in ("profile","policy"):
        del design[key]
    return design,panel,independent,cal,enc[1:1+len(planning)]


class FieldWorker(BoundedWorker):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs,align_native=True,restore_confidence=True)

    def _train(self,root,rows):
        with (self.directory/"attempt.json").open("xb") as f:
            f.write(canonical(dict(coverage=self.last_verified_coverage,count=len(rows))))
        try:
            return super()._train(root,rows)
        finally:
            path = root/"fit"/"fit_rejected.json"
            if path.exists():
                (self.directory/"steps.json").write_bytes(canonical(read(path)["history"]))


def run(root):
    import mlx.core as mx
    from slie_cpp.internal_debug import load_decoder
    from slie_cpp.profile import SensitivityProfile,observe
    mx.set_default_device(mx.cpu)
    spec,panel,independent,cal,prefixes = setup()
    if sha(MODEL)!=ORIGINAL or (root/"verified").exists():
        raise ValueError("changed source or attempt already started")
    profile = root/"profile.npz"
    if not profile.exists():
        with (root/"protocol.json").open("xb") as out:
            out.write(canonical(spec))
        net,cfg = load_decoder(MODEL,root,BUILD)
        prof = SensitivityProfile(ORIGINAL,{k:v.shape for k,v in net.candidates.items()})
        for x in prefixes:
            prof.add(observe(net,list(x),int(cfg["context_length"])),tokens=x)
        prof.save(profile)
        del net
    if canonical(spec)!=(root/"protocol.json").read_bytes():
        raise ValueError("changed protocol")
    bank = PlanningBank("synthetic",ORIGINAL,sha(profile),prefixes,6,time.time()+3600,True,4,True)
    policy = VerifiedPlanning(bank,1,cal,spec["inputs"],tuple(r[0] for r in spec["planning"]),
                              tuple(LineEvidence(y.encode(),y.encode(),True) for _,_,y in spec["planning"]),
                              (("minimum",1),),paired_contexts=True,require_all_fields=True)
    raw = tokenize([s for p,y in spec["groups"]["repair"]+spec["guards"] for s in (p,p+y+"\n")])
    seq = []
    for x,full in zip(raw[::2],raw[1::2],strict=True):
        if full[:len(x)]!=x or len(full)!=len(x)+2:
            raise ValueError("unexpected boundary")
        seq.append((x,full[len(x):]))
    for serial in (True,False):
        roles = [all(t==w for t,w,_ in row) for row in scores(MODEL,seq,BUILD,serial=serial)]
        if roles!=[False,False,True]:
            raise ValueError(("unexpected native roles",roles))
    spec.update(profile=bank.profile,policy=policy.input_id(),repairs=seq[:2],replay=seq[2:])
    (root/"design.json").write_bytes(canonical(spec))
    run_arm(root,"verified",spec,panel,seq[:2],seq[2:],bank,policy,independent,
            worker_type=FieldWorker,verify=True,profile=profile)


if __name__=="__main__":
    run(Path(sys.argv[1]))
