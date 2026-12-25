"""Frozen prospective transfer study of the saved whole-answer adapter."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.analyze_formula_transfer import locked,q
from experiments.formula_transfer import fresh,tasks
from experiments.token_traces import audit_answers
from experiments.analyze_formula import exact
from slie_cpp.bit_witness import check

DIGEST = "d55ea43354545dc505d7cd9cf270f2914ab1af336955bcc0af03435cb539b34b"
RECIPE = "c43fffb0a6973b10a8f4c7616f7dfff78e4eab9f4bf5a25ac677a8249ed30fa2"
# Constant, x, y, xx, xy, yy. Expressions are a second representation
# for fixture checks and never included in generation.
PRIMARY = [
 ("(x+2)*(y+5)",(10,5,2,0,1,0),"garden_extension width length Find the new rectangular area after increasing width by two and length by five."),
 ("(x-2)*(y-2)",(4,-2,-2,0,1,0),"interior_pixels rows columns Count pixels left after stripping a one pixel border on all four sides."),
 ("(x+y)*3",(0,3,3,0,0,0),"triple_visit entry parking Each visit costs entry plus parking. Find the price of three visits."),
 ("x*(y+2)",(0,2,0,0,1,0),"spare_parts kits pieces Every kit holds pieces ordinary parts and two spare parts. Count all parts."),
 ("y*(x-2)",(0,0,-2,0,1,0),"train_capacity coaches seats The first and last coaches are empty. All others are full. Count passengers given seats per coach."),
 ("(x+y)**2",(0,0,0,1,2,1),"paved_square original added A square has its side length increased by added from original. Find its new area."),
 ("x*x+2*y*y",(0,0,0,1,0,2),"quilt_area large small Add the areas of one large square and two small squares given their side lengths."),
 ("(x+1)*y",(0,0,1,0,1,0),"extra_shift shifts hours Work one extra shift of the same length. Find total hours given hours per shift."),
 ("3*y-2*x",(0,-2,3,0,0,0),"two_steps start following Given the first two values of an arithmetic progression return the fourth value."),
 ("2*x+y",(0,2,1,0,0,0),"open_frame upright beam Total length of two identical uprights and a single beam."),
 ("x*y+3",(3,0,0,0,1,0),"prize_pool entrants fee Count entry money with a three unit donation added once."),
 ("x*x-y",(0,0,-1,1,0,0),"usable_plots side blocked A square field of unit plots has the given number of blocked plots. Count usable plots."),
 ("(x+2)**2-y*y",(4,4,0,1,0,-1),"enlarged_tile side cutout Increase the square side by two then remove a square of side cutout. Return remaining area."),
 ("x*(x-y)",(0,0,0,1,-1,0),"trimmed_sheet edge strip A square sheet loses a strip of width strip along one edge. Find the remaining area."),
 ("x+y-1",(-1,1,1,0,0,0),"shared_stop outbound inbound The stop lists overlap at exactly one stop. Count distinct stops given the two list lengths."),
 ("4*x+7*y",(0,4,7,0,0,0),"ticket_total children adults Child tickets cost four and adult tickets seven. Find the full cost."),
]
CONFIRMATION = [
 ("(x+6)*(y+1)",(6,1,6,0,1,0),"expanded_hall seats rows Add six seats to every row and add one full row of the new size. Find capacity."),
 ("(x-3)*(y-1)",(3,-1,-3,0,1,0),"photo_windows height width Count placements of windows four pixels high and two wide inside an image."),
 ("4*(x+y)",(0,4,4,0,0,0),"conference_cost hotel food Hotel and food are daily charges. Return expenses for four days."),
 ("x*(y+3)",(0,3,0,0,1,0),"library_stock shelves books Each shelf starts with the given number of books. Add three per shelf. Count the final stock."),
 ("(x-3)*y",(0,0,-3,0,1,0),"discard_carton cartons bottles Three cartons break. Find bottles left given bottles per carton."),
 ("(x+2*y)**2",(0,0,0,1,4,4),"band_area edge border A square has a border added on every side of width border. Find the total area including the original square."),
 ("2*x*x+y*y",(0,0,0,2,0,1),"floor_panels regular special Two regular square panels and one special square panel have the given side lengths. Find total area."),
 ("(x+2)*y",(0,0,2,0,1,0),"hotel_bill nights rate Stay two nights longer at the same nightly rate. Find total cost."),
 ("3*x-2*y",(0,3,-2,0,0,0),"past_reading recent previous Project two time steps beyond recent at the same rate of change from previous."),
 ("x+3*y",(0,1,3,0,0,0),"tool_bill handle blade A tool comes with one handle and three blades. Total their prices."),
 ("x*y+9",(9,0,0,0,1,0),"invoice_total units rate Compute the amount due including a single surcharge of nine."),
 ("x+y*y",(0,1,0,0,0,1),"add_courtyard lawn edge Add a square courtyard of side edge to the existing lawn area."),
 ("x*x-(y+1)**2",(-1,0,-2,1,0,-1),"cut_paper size opening From a square of side size remove a square whose side is one longer than opening. Find area left."),
 ("y*(y-x)",(0,0,0,0,-1,1),"shorten_board amount side A square board has one dimension shortened by amount. Find the final rectangular area."),
 ("x+y+1",(1,1,1,0,0,0),"group_size visitors staff Count visitors and staff plus one guide."),
 ("6*x+5*y",(0,6,5,0,0,0),"shipment_mass big small Large parcels weigh six and small parcels weigh five. Find total weight."),
]

CONTROLS = [
 ("&","mask_intersection proposed permitted Keep bits shared by these two integers."),
 ("|","mask_union received transmitted Return the bitwise OR of these integers."),
 ("^","mask_delta observed expected Find bits differing between the two integer masks."),
 ("&","common_ports active enabled Compute bitwise AND on the port masks."),
 ("|","all_alerts earlier later An alert bit should be set if present in either integer or both."),
 ("^","switch_flags state toggles Toggle the integer state bits specified by toggles using XOR."),
 ("&","matching_pixels layer stencil The output mask contains just the bits set in both input masks."),
 ("|","join_masks east west Return an integer with every bit set in at least one input."),
 ("^","changed_pins before after Return the bitwise exclusive OR of these integers."),
 ("&","agreed_options local remote Use bitwise conjunction to combine the integer option sets."),
 ("|","collect_tags original extras Combine these integer flags using inclusive OR."),
 ("^","flip_word data control Apply bitwise XOR to data and control."),
]


def banks():
    previous = [(c,*t[1:]) for _,c,_,t,_ in tasks()]+sum(fresh().values(),[])
    names = {t[1] for t in previous}
    descs = {t[-1] for t in previous}
    seen = {tuple(t[0]) for t in previous}
    groups = {}
    for group,rows in (("primary",PRIMARY),("confirmation",CONFIRMATION),("controls",CONTROLS)):
        group_tasks = []
        for row in rows:
            coeff,text = row[-2:]
            if group!="controls":
                if coeff in seen or not exact("x","y",coeff,(row[0]+"\n").encode()):
                    raise ValueError("overlap or bad coefficients "+text)
                seen.add(coeff)
            name,a,b,desc = text.split(" ",3)
            if name in names or desc in descs or a==b:
                raise ValueError("duplicate prompt "+text)
            names.add(name)
            descs.add(desc)
            group_tasks.append((coeff,name,a,b,desc))
        groups[group] = group_tasks
    return groups


def plan(build,model,source,fit):
    _,former = locked(build,model,source,fit)
    report = json.loads((fit/"fit.json").read_text())
    if (former["digest"]!=DIGEST or report["info"]["recipe_id"]!=RECIPE or
            report["info"]["steps"]!="24" or report["no_loss_stop"] is not True or
            report["body_only"] is not False):
        raise ValueError("different candidate")
    with model.open("rb") as f:
        model_id = hashlib.file_digest(f,"sha256").hexdigest()
    return dict(model=model_id,adapter=DIGEST,recipe=RECIPE,banks=banks(),
                require_gains=["primary","confirmation"],max_losses=0,release=False,
                widths=[4,1],limit=16,backend="metal",judge="exact polynomial or bit equivalence v1")


def generate(build,model,source,fit,out):
    spec = plan(build,model,source,fit)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec,indent=2))
    prompts = sum(spec["banks"].values(),[])
    for width in spec["widths"]:
        with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
            slot = engine._stage(fit/"candidate.slie",DIGEST,q.BASE,final_down=True)
            for label in (("base","fit") if width==4 else ("fit","base")):
                records = q.trace(engine,slot if label=="fit" else 0,
                                  prompts if width==4 else prompts[::-1],width)
                (out/f"{label}-{width}.json").write_text(json.dumps(records))
            if not engine._retire(slot):
                raise ValueError("retirement failed")


def judge(t,answer):
    raw = bytes.fromhex(answer["raw"])
    if isinstance(t[0],str):
        return check(t,raw).status=="equivalent"
    return exact(t[2],t[3],t[0],raw)


def compare(group,base,fit):
    before,after = [{t[1] for t in group if judge(t,bank[q.prompt(t)])} for bank in (base,fit)]
    return dict(count=len(group),base=len(before),fit=len(after),
                wins=sorted(after-before),losses=sorted(before-after))


def score(build,model,source,fit,out):
    spec = plan(build,model,source,fit)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("trial drift")
    keys = {q.prompt(t) for t in sum(spec["banks"].values(),[])}
    results = []
    for name in ("base","fit"):
        a,b = [json.loads((out/f"{name}-{width}.json").read_text()) for width in spec["widths"]]
        if (set(a)!=keys or set(b)!=keys or
                any(a[k][v]!=b[k][v] for k in keys for v in ("raw","generated"))):
            raise ValueError("replay drift")
        results.extend([a,b])
    count = audit_answers(build/"slie",model,results)
    scores = {s:compare(group,results[0],results[2]) for s,group in spec["banks"].items()}
    passed = (all(scores[s]["wins"] for s in spec["require_gains"]) and
              sum(len(r["losses"]) for r in scores.values())<=spec["max_losses"])
    return dict(scores=scores,checked=count,passed=passed,release=False)


if __name__=="__main__":
    args = list(map(Path,sys.argv[2:]))
    if sys.argv[1]=="run":
        generate(*args)
    elif sys.argv[1]!="score":
        raise ValueError("expected run or score")
    print(json.dumps(score(*args),indent=2))
