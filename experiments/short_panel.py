"""Separate public example retrieval panel with disjoint polynomial targets."""
from experiments.formula_holdout import banks,exact,tasks,fresh,q

PRIMARY = [
 ("(x+1)*(y+2)",(2,2,1,0,1,0),"extend_matrix rows columns Count cells after adding one row and two columns to a rectangular matrix."),
 ("(x-2)*(y-3)",(6,-3,-2,0,1,0),"moving_kernel height width Count possible positions of a three by four kernel in this matrix."),
 ("(x+3)**2",(9,6,0,1,0,0),"patio_area side unused Increase a square side by three and return the resulting area. Ignore unused."),
 ("x*x+3*y",(0,0,3,1,0,0),"tent_space edge depth Combine a square tent of side edge with a strip three units wide and depth units long."),
 ("(x-1)**2-y*y",(1,-2,0,1,0,-1),"mat_area span hole Find outer square area less a square hole given outer side span minus one and hole side hole."),
 ("2*(x+y)+1",(1,2,2,0,0,0),"return_route bus train Find the round trip fare with a single booking fee of one. Each way includes both fares."),
 ("2*y-x+1",(1,-1,2,0,0,0),"project_change start end Continue the arithmetic progression by one step then add one."),
 ("x*(y+4)",(0,4,0,0,1,0),"supply_rows rows count Add four extra seats to each row. Count all seats given the original count per row."),
 ("3*x+y",(0,3,1,0,0,0),"three_pens pen notebook Find total cost of three pens and a notebook using the two unit prices."),
 ("x*x+y*y+2",(2,0,0,1,0,1),"stone_order left right Add areas of two square paths of the given side lengths then add two extra units."),
 ("x*y-1",(-1,0,0,0,1,0),"missing_tile height width Find how many tiles remain in a rectangular grid after one tile is removed."),
 ("(x+1)*(x+y)",(0,1,1,1,1,0),"garden_plot side depth Find area given width side plus one and length side plus depth.")]

CONFIRMATION = [
 ("(x+2)*(y+3)",(6,3,2,0,1,0),"add_margins width height Return the new rectangle area with two extra width units and three extra height units."),
 ("(x-4)*(y-4)",(16,-4,-4,0,1,0),"inner_image rows columns Count pixels left after removing a border two pixels deep on all four edges."),
 ("(y+2)**2",(4,0,4,0,0,1),"square_border unused side Find area of a square including a border of width one around it. Ignore unused."),
 ("y*y+4*x",(0,4,0,0,0,1),"plot_union depth side A square of side side adjoins a strip of width four and depth depth. Find total area."),
 ("x*x-(y+2)**2",(-4,0,-4,1,0,-1),"enlarge_hole outer opening Find square frame area after increasing the side of its square opening by two. Inputs are side lengths."),
 ("2*(x+y)+5",(5,2,2,0,0,0),"round_trip rail boat Total cost of travelling by rail and boat each way plus a flat charge of five."),
 ("2*x-y-1",(-1,2,-1,0,0,0),"next_measure current previous Continue a constant increase for one more step then subtract one."),
 ("(x+4)*y",(0,0,4,0,1,0),"add_boxes boxes size Count the items in four extra boxes plus the original boxes given items per box."),
 ("x+4*y",(0,1,4,0,0,0),"lunch_cost meal drink Find cost of one meal and four drinks."),
 ("x*x+3*y*y",(0,0,0,1,0,3),"floor_tiles large small Find total area of one large square and three small squares given side lengths."),
 ("x*y-2",(-2,0,0,0,1,0),"two_empty rows columns Two seats in a rectangular theatre are empty. Count occupied seats."),
 ("y*(x+y+1)",(0,0,1,0,1,1),"combined_width length depth Multiply depth by the sum of length and depth plus one inside the parentheses.")]

CONTROL = [
 ("^","changed_flags old new Find which bits have changed from old to new using bitwise XOR."),
 ("&","shared_channels active ready Return the bitwise intersection of the two channel masks."),
 ("|","all_squares first second Each bit is a square on a board. Combine occupied squares using bitwise OR."),
 ("^","difference_set red blue Keep bits present in only one of the two integer sets."),
 ("&","visible_area mask layer Use bitwise AND to combine the area mask and layer."),
 ("|","union_flags alpha beta Set all bits present in either alpha or beta or both."),
 ("&","common_state previous current Return the bits high at both steps as an integer mask."),
 ("^","toggle_tiles tiles clicks Flip tiles marked in clicks by applying bitwise XOR.")]


def panel():
    old = sum(banks().values(),[])+sum(fresh().values(),[])+[(c,*t[1:]) for _,c,_,t,_ in tasks()]
    names = {t[1] for t in old}
    seen = {t[0] for t in old if type(t[0]) is tuple}
    texts = {t[4] for t in old}
    result = {}
    for name,rows in (("primary",PRIMARY),("confirmation",CONFIRMATION),("control",CONTROL)):
        group = []
        for row in rows:
            target,text = row[-2:]
            if name!="control":
                if target in seen or not exact("x","y",target,(row[0]+"\n").encode()):
                    raise ValueError("invalid or repeated formula "+text)
                seen.add(target)
            func,a,b,desc = text.split(" ",3)
            if func in names or desc in texts or a==b:
                raise ValueError("overlap "+text)
            names.add(func)
            texts.add(desc)
            group.append((target,func,a,b,desc))
        result[name] = group
    return result
