"""Prospective synthetic signatures for the fixed unanimity fallback."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_eval import ALL,OPS,load_candidate,STUDIES,import_module

CASES = [
 ("garden_beds","front_yard","back_yard","Integer masks record flower varieties. Mark varieties growing in {}.",
  "one yard but not both","both yards","at least one yard"),
 ("roster_bits","alpha_team","beta_team","Two integer sets represent team rosters. Keep players listed on {}.",
  "exactly one team","both teams","one or both teams"),
 ("rack_flags","upper","lower","Two bit masks represent occupied rack positions. Keep positions occupied {}.",
  "on one rack only","on each rack","on either rack or both"),
 ("device_readout","initial_state","final_state","For these two status integers return the positions where {}.",
  "the value switched","both values equal one","a one occurs in at least one value"),
 ("travel_flags","outward","homeward","Two integers identify passengers by bit. Mark passengers on {}.",
  "just one leg of the trip","both legs of the trip","either or both legs of the trip"),
 ("field_status","planted","watered","Use an integer mask to flag plots which were {}.",
  "planted or watered but not both","both planted and watered","planted or watered or both"),
 ("arrival_log","monday","tuesday","Two masks list arrivals. Select the bits of people who arrived {}.",
  "on only one of the two days","on both days","on at least one of these days"),
 ("display_word","old_pixels","new_pixels","The bits of these integers are pixels. Return a mask of pixels that {}.",
  "changed brightness","are bright in both images","are bright in at least one image"),
 ("store_stock","east_store","west_store","Each bit indicates a product. Keep products available {}.",
  "at a single store but not the other","at each store","at either store including both"),
 ("badge_scans","entry_log","exit_log","Two bit fields list badge scans. Identify badges {}.",
  "present in one log and absent from the other","seen in the two logs","seen in one or both logs"),
 ("member_bits","marathon","sprint","Two integer masks track athletes. Return athletes registered for {}.",
  "one event exclusively","both events","at least one event"),
 ("tower_signals","tower_a","tower_b","Two integers store detected signals as bits. Mark a signal if {}.",
  "one tower detected it and the other did not","the two towers detected it","it was detected by either or both towers"),
 ("pixel_layer","foreground","background","For two integer pixel masks the result bit should be high when {}.",
  "the input bits have unequal values","the input bits are simultaneously high","one or more input bits are high"),
 ("round_flags","first_pass","second_pass","Two integers encode successful checks. Keep checks that passed {}.",
  "once but not twice","twice","at least once"),
 ("reading_diff","saved_bits","live_bits","For each position of the two integer samples mark it if {}.",
  "the samples disagree there","neither sample has a zero there","the samples are not both zero there"),
 ("river_mask","high_tide","low_tide","Each integer mask maps submerged rocks. Select rocks submerged {}.",
  "at one tide alone","at both tides","at either tide or both"),
 ("beam_flags","blue","gold","Return the bitwise {} of the two beam flags.","exclusive OR","AND","OR"),
 ("paired_ports","input_ports","output_ports","Apply bitwise {} to these integer port sets.","XOR","AND","OR"),
 ("dual_status","host_status","guest_status","Compute bitwise {} for the two status words.","exclusive disjunction","conjunction","inclusive disjunction"),
 ("light_channels","inside","outside","Use bitwise {} to combine the two channel masks.","exclusive OR","AND","inclusive OR"),
]
TASKS = [(op,*r[:3],r[3].format(part)) for r in CASES for op,part in zip(OPS,r[4:],strict=True)]
MODES = ("direct","base","fit","stable_base","stable_fit")
SPLITS = {"primary":range(24),"confirmation":range(24,48),"retention":range(48,60)}


def payload():
    previous = ALL+[t for study in STUDIES for t in sum(import_module("experiments.down_"+study).BANKS.values(),[])]
    if (len(TASKS)!=60 or len(set(t[1] for t in TASKS))!=20 or len(set(t[4] for t in TASKS))!=60 or
            {t[1] for t in previous}&{t[1] for t in TASKS} or {t[4] for t in previous}&{t[4] for t in TASKS}):
        raise ValueError("overlapping trial")
    return "".join("\t".join(t[1:])+"\n" for t in TASKS)


def plan(source):
    return dict(digest=load_candidate(source).digest,rows=hashlib.sha256(payload().encode()).hexdigest(),
                rule="all-six-or-direct",orders="permutations of &|^",passes=2,
                primary_count=24,confirmation_count=24,retention_count=12,
                require_gain_on_both=True,allowed_losses=0,completion_p95_ms=2000,release=False)


if __name__=="__main__":
    source,out = map(Path,sys.argv[1:])
    manifest = plan(source)
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(manifest,indent=2))
    (out/"requests.tsv").write_text(payload())
