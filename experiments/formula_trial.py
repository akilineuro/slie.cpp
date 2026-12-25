"""Frozen Qwen trial with two visible examples and independent hidden scoring."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_qualification as q
from experiments.token_traces import audit_answers

# Coefficients of 1,x,y,xx,xy,yy. Visible examples are separately specified.
FIXTURES = [
 ((0,-1,1,0,0,0),(1,-7),"change start finish How much did the quantity increase from start to finish?",
  "gap actual target How far above actual is target, preserving sign?","subtract_reverse x y Return y minus x."),
 ((0,1,-1,0,0,0),(-1,7),"credit paid owed Find the signed surplus after covering what is owed.",
  "vacancy capacity occupied How many places remain, allowing negative results?","subtract a b Subtract b from a."),
 ((0,2,-1,0,0,0),(1,12),"mirror pivot point Reflect the point across the pivot on a number line.",
  "forecast latest previous Extend a constant change for one more step.","double_less u v Return twice u minus v."),
 ((0,-1,2,0,0,0),(4,-9),"next_value old current Continue this arithmetic progression one step.",
  "opposite position center Find the coordinate equally far beyond the center.","twice_last p q Subtract p from twice q."),
 ((0,2,2,0,0,0),(10,6),"border width height Find the perimeter of a rectangle.",
  "journey first second Two legs each way. Find the round trip distance.","pair_sum m n Double the sum of m and n."),
 ((0,1,0,0,1,0),(8,-5),"supplies size groups Count one full group in reserve plus all requested groups.",
  "stock pack orders Ship one bonus pack alongside the ordered packs. Count items.","extra_pair r s Multiply r by one more than s."),
 ((0,0,-1,0,1,0),(3,-8),"chairs rows seats Every row except the first is full. Count people.",
  "shipment boxes units One box was lost. Count the units delivered.","less_one i j Multiply j by one less than i."),
 ((0,0,0,1,-2,1),(1,49),"loss estimate truth Find the squared prediction error.",
  "distance left right Find squared distance on the number line.","delta_squared a b Square the difference of a and b."),
 ((0,0,0,1,0,-1),(-5,21),"frame outer inner Find outer square area less inner square area given side lengths.",
  "area_change new_side old_side Find the signed increase in square area.","diff_squares x y Return x squared minus y squared."),
 ((0,0,0,1,0,1),(13,29),"radius horizontal vertical Find squared distance to the origin.",
  "energy real imag Find the squared magnitude of this complex number.","norm_squared u v Add the squares of u and v."),
 ((1,-1,-1,0,1,0),(2,-12),"cells lines columns Count elementary rectangles between adjacent horizontal and vertical grid lines.",
  "tiles height width Count all two by two windows in a rectangular array.","adjust_both f g Subtract one from each argument then multiply."),
 ((0,0,0,1,1,0),(10,15),"plots side depth Combine a square with an adjacent strip of the same width and given depth.",
  "panels span extension Find the area with width span and length extended from span by extension.","scaled_sum c d Multiply c by the sum of c and d."),
]
VISIBLE = ((2,3),(5,-2))
SPLITS = ("primary","confirmation","retention")


def reference(coeff,x,y):
    return sum(c*z for c,z in zip(coeff,(1,x,y,x*x,x*y,y*y),strict=True))


def tasks():
    for coeff,outputs,*texts in FIXTURES:
        if tuple(reference(coeff,*p) for p in VISIBLE)!=outputs:
            raise ValueError("fixture mismatch")
        cases = tuple((*p,z) for p,z in zip(VISIBLE,outputs,strict=True))
        for split,text in zip(SPLITS,texts,strict=True):
            name,a,b,desc = text.split(" ",3)
            # No reference expression or coefficients in either request.
            base = (None,name,a,b,desc)
            example = desc+" Examples: "+"; ".join(f"{name}({x}, {y}) == {z}" for x,y,z in cases)+"."
            yield split,coeff,cases,base,(*base[:4],example)


def plan():
    return dict(fixtures=FIXTURES,visible=VISIBLE,splits=SPLITS,limit=16,
                switch="visible fail to visible pass only",max_degree=4,
                require_gain=["primary","confirmation"],max_losses=0,max_false_switches=0,
                release=False)


def run(build,model,out):
    prompts = [t for *_,base,retry in tasks() for t in (base,retry)]
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(plan(),indent=2))
    with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
        first = q.trace(engine,0,prompts,4)
        second = q.trace(engine,0,prompts[::-1],1)
    for k,row in first.items():
        if any(row[f]!=second[k][f] for f in ("raw","generated")):
            raise ValueError("replay mismatch")
    print(audit_answers(build/"slie",model,[first,second]))
    (out/"answers.json").write_text(json.dumps([first,second]))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
