"""Predeclare fresh zero-example tasks before running either model."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_fit import prepare,verify,q,tasks
from experiments.formula_search import library,expand,parse,exact

# Expected values for (7,3) and (13,5) accompany each reference independently.
# The first two banks use the five repaired functions in new contexts.
BANKS = {
"primary":[
 ("2*y-x",-1,-3,"reflect_point x y Reflect coordinate x across a mirror located at y."),
 ("2*y-x",-1,-3,"extrapolate earlier later Given two consecutive terms of an arithmetic sequence find the third."),
 ("2*(x+y)",20,36,"fence length breadth How much fencing fully encloses this rectangular field?"),
 ("2*(x+y)",20,36,"commute walk ride A return trip takes as long as the outward walk and ride. Give total time for both ways."),
 ("x*x-y*y",40,144,"hollow_tile edge hole Find the remaining area of a square tile with a square hole. Inputs are side lengths."),
 ("x*x-y*y",40,144,"square_gap big small Subtract the area of the small square from the area of the big square given side lengths."),
 ("(x-1)*(y-1)",12,48,"intersections verticals horizontals How many unit spaces lie between adjacent lines of this rectangular grid?"),
 ("(x-1)*(y-1)",12,48,"trim_grid rows cols Count cells after removing the bottom row and right column."),
 ("x*(x+y)",70,234,"expanded_area base extra Compute the area of a rectangle with width base and length base plus extra."),
 ("x*(x+y)",70,234,"bonus_load carts spare Each cart carries as many boxes as there are carts plus spare boxes per cart. Count all boxes.")],
"confirmation":[
 ("2*y-x",-1,-3,"temperature first second Forecast the next temperature assuming the same signed change."),
 ("2*y-x",-1,-3,"other_end endpoint midpoint Given one endpoint and the midpoint on a number line find the other endpoint."),
 ("2*(x+y)",20,36,"wire_needed long_edge short_edge Join four edges of a rectangle. Find their total length."),
 ("2*(x+y)",20,36,"two_meals main drink Two people each buy a main and a drink. Compute the total bill."),
 ("x*x-y*y",40,144,"energy_gain final_speed initial_speed Return the increase in squared speed."),
 ("x*x-y*y",40,144,"board_cut width cut A square piece of side cut is removed from a square of side width. How much area remains?"),
 ("(x-1)*(y-1)",12,48,"submatrices h w Count the possible placements of a two by two submatrix."),
 ("(x-1)*(y-1)",12,48,"exclude leaders helpers How many pairs can be formed after one person leaves each group? Choose one from each."),
 ("x*(x+y)",70,234,"longer_sheet width increase A square sheet gains increase units along one side only. Compute its new area."),
 ("x*(x+y)",70,234,"new_seats rows added A square seating plan has rows rows. Add added seats to every row and count all seats.")],
"novel":[
 ("7*x+11*y",82,146,"box_cost crates bundles Each crate costs seven and each bundle eleven. Find the total price."),
 ("x*y+17",38,82,"shipping quantity price Find the order cost including a flat fee of seventeen."),
 ("x*x+5*y",64,194,"combined side strips Add the area of a square of side side to the area of strips rectangles of area five each."),
 ("x*y-19",2,46,"remaining packs size Find the number of items after taking nineteen from the packed total."),
 ("(x+3)*(y+4)",70,144,"resize height width Compute area after adding three to the height and four to the width."),
 ("x*x+2*x*y+y*y+1",101,325,"offset_square left right Square the sum of both values then add one."),
 ("3*x*x-2*y",141,497,"net_score wins penalties Triple the square of wins then deduct two for each penalty."),
 ("x*y+y*y+6",36,96,"bonus_area span depth Add six to the combined area of a span by depth rectangle and a square of side depth.")],
"retention":[
 ("x+y",10,18,"pool amount deposit Return the sum of these two integers."),
 ("x-y",4,8,"spent initial final Subtract final from initial."),
 ("x*y",21,65,"rectangle length height Multiply the dimensions to find area."),
 ("y-x",-4,-8,"offset start end Compute end minus start."),
 ("x*x+y*y",58,194,"length_sq x y Return x squared plus y squared."),
 ("(x-y)**2",16,64,"error_sq observed predicted Compute the square of observed minus predicted taken together."),
 ("x+2*y",13,23,"fare adult child Add one adult fare and two child fares."),
 ("x*y+x",28,78,"pack_extra size count Multiply size by count then add size.")],
}


def key(text):
    return {k:v for k,v in expand(parse("x","y",(text+"\n").encode()),"x").items() if v}


def fresh():
    known = {t[1] for _,_,_,t,_ in tasks()}
    allowed = [key(t) for t,_ in library()]
    result = {}
    for split,group in BANKS.items():
        result[split] = []
        for expr,u,v,text in group:
            coeff = key(expr)
            if split=="novel" and coeff in allowed:
                raise ValueError("library overlap "+expr)
            powers = [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]
            if set(coeff)-set(powers) or [sum(c*x**i*y**j for (i,j),c in coeff.items())
                    for x,y in ((7,3),(13,5))]!=[u,v]:
                raise ValueError("invalid reference "+expr)
            name,a,b,desc = text.split(" ",3)
            if name in known:
                raise ValueError("signature overlap")
            known.add(name)
            result[split].append((tuple(coeff.get(k,0) for k in powers),name,a,b,desc))
    return result


def inputs(build,model,source,out):
    report = json.loads((out/"fit.json").read_text())
    body,counts,training,guards = prepare(build,model,source,body_only=report.get("body_only",False),
                                          expression_only=report.get("expression_only",False))
    if (report["training"]!=training or report["guards"]!=guards or
            report["input_digest"]!=hashlib.sha256(body).hexdigest()):
        raise ValueError("fit drift")
    verify(out/"candidate.slie",report["info"],counts)
    groups = {"repairs":[],"protected":[],"other":[]}
    for _,coeff,_,base,_ in tasks():
        p = q.prompt(base)
        groups["repairs" if p in training else "protected" if p in guards else "other"].append((coeff,*base[1:]))
    groups.update(fresh())
    digest = report["info"]["adapter_id"]
    return groups,dict(digest=digest,banks=groups,require_gains=["repairs","primary","confirmation"],
                       max_losses=0,limit=16,release=False)


if __name__=="__main__":
    build,model,source,out = map(Path,sys.argv[1:])
    _,plan = inputs(build,model,source,out)
    with (out/"plan.json").open("x") as f:
        json.dump(plan,f,indent=2)
