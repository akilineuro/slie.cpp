"""Lock a development choice, compare with full strength on previously unused prompts."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import slice_strength as s, slice_strength_refine as refine
from experiments.slice_strength import q,r,f,check,SEEDS,save
from experiments.slice_repair_replay import exact,bitcheck
from experiments.slice_retry_matrix import mapping

PARAPHRASES={
 "trim":"Discard depth records at both extremities. Keep only the interior, even if empty.",
 "front":"Make a copy of the first depth entries and put it before the original stream.",
 "bookends":"Join the leading depth records to the trailing depth records. Preserve overlaps twice.",
 "thirds":"From the final block of depth entries take offsets 0, 3, 6 and so on.",
 "before":"Remove the trailing depth items. Take alternate entries from the beginning of what remains.",
 "backwards":"Drop a suffix of length depth, then read the remaining records from right to left.",
 "suffix_first":"Reverse the part starting at depth and prepend that reversed part to the entire original list."}
OPERATIONS=(
 ("trailing_window","Discard the last depth entries and take at most the first five of the remainder.",
  lambda a,k:a[:len(a)-k][:5],lambda n,k:range(min(5,n-k))),
 ("odd_inner","Take the second, fourth and subsequent even-numbered entries of the interior after trimming depth from each end.",
  lambda a,k:a[k+1:len(a)-k:2],lambda n,k:range(k+1,n-k,2)),
 ("reverse_triples","Discard the last depth entries and read backwards from the last remaining entry in steps of three.",
  lambda a,k:a[:len(a)-k][::-3],lambda n,k:range(n-k-1,-1,-3)),
 ("trailing_stride","Keep every fifth element starting with the first of the final depth elements.",
  lambda a,k:a[len(a)-k::5],lambda n,k:range(n-k,n,5)),
 ("strided_head","Return positions 0, 4, 8 and so on strictly before depth.",
  lambda a,k:a[:k:4],lambda n,k:range(0,k,4)),
 ("clipped_reverse","Return up to two records from index depth, in reverse order.",
  lambda a,k:a[k:k+2][::-1],lambda n,k:range(min(n,k+2)-1,k-1,-1)),
 ("every_fifth","Start at index depth plus two and take every fifth entry.",
  lambda a,k:a[k+2::5],lambda n,k:range(k+2,n,5)),
 ("skip_block","Remove up to three items from index depth, preserving all other entries.",
  lambda a,k:a[:k]+a[k+3:],lambda n,k:[i for i in range(n) if i<k or i>=k+3]),
 ("join_head","Prepend the first depth entries in order to a reversed copy of the whole list.",
  lambda a,k:a[:k]+a[::-1],lambda n,k:list(range(k))+list(range(n-1,-1,-1))),
 ("append_end","Reverse the whole list and append its original last depth entries in forward order.",
  lambda a,k:a[::-1]+a[len(a)-k:],lambda n,k:list(range(n-1,-1,-1))+list(range(n-k,n))),
 ("take_prefix","Exclude the last depth items and concatenate the remaining prefix with itself.",
  lambda a,k:a[:len(a)-k]*2,lambda n,k:list(range(n-k))*2),
 ("skip_count","Discard the first depth and last one entries, then take alternate elements from the start of the remainder.",
  lambda a,k:a[k:-1:2],lambda n,k:range(k,n-1,2)))
CONTROLS=[
 ((0,2,2,0,0,0),"fence_run","east_west","north_south","Find the perimeter of the rectangular field."),
 ((0,2,2,0,0,0),"twice_sum","red","blue","Double the sum of red and blue."),
 ((0,0,0,0,1,0),"tile_area","side_a","side_b","Compute the area of a rectangular tile."),
 ((0,0,0,1,0,1),"motion_energy","vx","vy","Return vx squared plus vy squared."),
 ((0,0,0,1,0,1),"point_distance2","u","v","Return the sum of the squares of u and v."),
 ((0,0,0,1,-2,1),"residual_energy","actual","predicted","Return the square of actual minus predicted as a single squared difference."),
 ((0,1,1,0,0,0),"all_orders","shipped","pending","Add both order counts."),
 ((0,1,-1,0,0,0),"available_rooms","capacity","reserved","Subtract the reserved room count from capacity."),
 ("|","feature_union","installed","requested","Return the bitwise OR of both feature sets."),
 ("|","alert_mask","indoor","outdoor","Keep each bit present in either alert mask."),
 ("&","both_views","visible","allowed","Compute the bitwise intersection of these two integer masks."),
 ("&","common_bits","sky","sea","Return the bitwise AND of both inputs."),
 ("^","different_flags","local_flags","remote_flags","Use bitwise XOR to identify the differing bits."),
 ("^","light_changes","yesterday","today","Set bits that changed between the two integer light masks.")]


def make(name,desc):
    return (name,"resample","stream","depth",desc+" Use list slicing on stream. 0 <= depth <= len(stream).")


PANELS=dict(reworded=[make(k,v) for k,v in PARAPHRASES.items()],
            novel=[make(k,v) for k,v,*_ in OPERATIONS],controls=CONTROLS)
TASKS=sum(PANELS.values(),[])


def expected(t,n,k,second):
    if t in PANELS["reworded"]:
        return mapping(next(x for x in f.TASKS if x[0]==t[0]),n,k,second)
    _,_,a,b=OPERATIONS[PANELS["novel"].index(t)]
    return tuple(b(n,k) if second else a(list(range(n)),k))


def wins(tasks,bank):
    names=set()
    for t in tasks:
        raw=bytes.fromhex(bank[q.prompt(t)]["raw"])
        if t in CONTROLS:
            result=(bitcheck(t,raw).status=="equivalent" if type(t[0]) is str else exact(t[2],t[3],t[0],raw))
        else:
            result=r.slice_checks.verify(t[2],t[3],raw,lambda n,k:expected(t,n,k,True),limit=64).status=="pass"
        if result:
            names.add(t[1] if t in CONTROLS else t[0])
    return names


def evaluate(base,trial):
    result={}
    for panel,tasks in PANELS.items():
        a,b=wins(tasks,base),wins(tasks,trial)
        result[panel]=[len(a),len(b),sorted(b-a),sorted(a-b)]
    return result


def gate(rows):
    return len(rows)==len(SEEDS) and all(row["reworded"][2] and row["novel"][2]
        and not any(v[3] for v in row.values()) for row in rows)


def run(mode,build,model,lib,first,root,initial,source,out):
    check(mode in ("run","audit"),"bad mode")
    choice=refine.run("audit",build,model,lib,first,root,initial,source)
    prompts=set(map(q.prompt,TASKS))
    check(len(prompts)==len(TASKS) and not prompts.intersection(r.read(root,"base")[0]),"task overlap")
    for t in TASKS:
        if t not in CONTROLS:
            for n in range(65):
                for k in range(n+1):
                    check(expected(t,n,k,False)==expected(t,n,k,True),"bad holdout rule")
    strengths=sorted({choice,1000}-{0})
    design=dict(driver=r.digest(__file__),decision=r.digest(source/"selection.json"),choice=choice,
                panels=PANELS,release=False,criterion="both seeds gain on reworded and novel with no loss")
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save(out,"plan",design)
        with q.Engine(model,slots=2048,backend="metal",concurrency=4,q8=False) as e:
            check(Path(e._lib._name).samefile(lib),"wrong library")
            base=r.replay(e,0,TASKS)
            save(out,"base",base)
            for level in strengths:
                for seed in SEEDS:
                    path,adapter=s.candidate(root,source,level,seed)
                    slot=e._stage(path,adapter,q.BASE,final_down=True)
                    try:
                        pair=r.replay(e,slot,TASKS)
                        save(out,f"{level}-{seed}",pair)
                    finally:
                        check(e._retire(slot),"retirement failed")
                    print(level,seed,evaluate(base[0],pair[0]),flush=True)
            save(out,"retired",q.trace(e,0,TASKS,4))
    check(r.read(out,"plan")==json.loads(json.dumps(design)),"changed design")
    banks=r.read(out,"base")
    r.validate(banks,TASKS)
    for level in strengths:
        results=[]
        for seed in SEEDS:
            pair=r.read(out,f"{level}-{seed}")
            r.validate(pair,TASKS)
            results.append(evaluate(banks[0],pair[0]))
            banks.extend(pair)
        print(level,results,"gate",gate(results))
    restored=r.read(out,"retired")
    r.validate([banks[0],restored],TASKS)
    print("holdout records",r.audit_answers(build/"slie",model,[*banks,restored]))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
