"""Evaluate wider last-block replay on separate development and fresh prompts."""
import sys
if __package__:
    from .final_down_trial import TASKS, collect, score, passes_screen
else:
    from final_down_trial import TASKS, collect, score, passes_screen

DEV = [TASKS[5], TASKS[7]]
FRESH = [
    ("^", "detect_edges", "past", "present", "Find every bit that switched value between the two integers."),
    ("^", "disjoint_flags", "a_flags", "b_flags", "Return the non-overlapping parts of these flag masks."),
    ("^", "different_switches", "rack_a", "rack_b", "Set one bit per switch that is on in exactly one rack."),
    ("^", "invert_selected", "word", "pattern", "Toggle all the bits of word indicated by pattern."),
    ("^", "odd_bits", "u", "v", "Combine the two masks, cancelling bits they have in common."),
    ("^", "exclusive_channels", "rx", "tx", "Return a mask of channels active in one direction but not both."),
    ("&", "persistent_bits", "past", "present", "Return all bits that stayed set across the two samples."),
    ("&", "matching_flags", "a_flags", "b_flags", "Return the overlapping parts of these flag masks."),
    ("&", "lit_switches", "rack_a", "rack_b", "Set one bit per switch that is on in both racks."),
    ("&", "filter_word", "word", "pattern", "Clear every bit of word where pattern is zero."),
    ("&", "shared_ones", "u", "v", "Keep the bits set in both binary values."),
    ("&", "duplex_channels", "rx", "tx", "Return a mask of channels active in both directions."),
    ("|", "gather_flags", "a_flags", "b_flags", "Combine flags by bitwise OR."),
    ("|", "active_lines", "rx", "tx", "Include every line active in at least one direction."),
    ("+", "count_votes", "yes", "no", "Return the total number of votes."),
    ("-", "net_change", "past", "present", "Subtract past from present.", "reverse"),
]

CONFIRM = [
    ("^", "single_owner", "team_a", "team_b", "Keep only flags belonging to exactly one team."),
    ("^", "mismatch_map", "source", "replica", "Mark positions where the corresponding bits disagree."),
    ("^", "outside_overlap", "low", "high", "Extract the non-overlapping bits from a pair of bitfields."),
    ("^", "changed_lights", "morning", "evening", "A one means the light is on. Identify lights on at only one of the two times."),
    ("^", "unpaired", "north", "south", "Return the mask of bits set on just one side."),
    ("^", "difference_mask", "required", "actual", "Return the symmetric difference of the two sets of enabled bits."),
    ("&", "joint_owner", "team_a", "team_b", "Keep only flags belonging to both teams."),
    ("&", "common_set", "source", "replica", "Mark positions where the corresponding bits are both one."),
    ("&", "inside_overlap", "low", "high", "Extract the overlapping bits from a pair of bitfields."),
    ("&", "steady_lights", "morning", "evening", "A one means the light is on. Identify lights on at both times."),
    ("&", "paired", "north", "south", "Return the mask of bits set on both sides."),
    ("&", "satisfied", "required", "actual", "Keep the bits set in both masks."),
    ("|", "all_owners", "team_a", "team_b", "Return the bitwise union of the teams' flags."),
    ("|", "seen", "morning", "evening", "Include all bit positions set at least once."),
    ("*", "volume", "area", "depth", "Multiply area by depth."),
    ("%", "bucket", "key", "size", "Return key modulo size."),
]

NAMES = ("base", "protected", "wide")

def evaluate(raw, tasks=FRESH):
    predictions = [line for line in raw.splitlines() if line.startswith("PRED ")]
    print("Development examples")
    dev = score("\n".join(predictions[:len(DEV)]), DEV, NAMES)
    print("Confirmation prompts" if tasks is CONFIRM else "Development sweep")
    fresh = score("\n".join(predictions[len(DEV):]), tasks, NAMES)
    # The native fixture also asserts the narrow condition's training and control answers.
    controls = [line for line in raw.splitlines() if line.startswith("wide original ")]
    if len(controls) != 1:
        raise ValueError("missing or duplicated control results")
    valid = controls[0] == "wide original [ incoming_mask ^ outgoing_mask] control [ incoming_mask & outgoing_mask]"
    accepted = valid and passes_screen(dev, 2, DEV) and passes_screen(fresh, 2, tasks)
    print("Combined wide decision", "passes screen" if accepted else "reject")
    return accepted

if __name__ == "__main__":
    flag = sys.argv[1:2]
    mode = "--early" if flag in (["--early"], ["--confirm"]) else "--broad"
    tasks = CONFIRM if flag == ["--confirm"] else FRESH
    args = sys.argv[2:] if mode == "--early" else sys.argv[1:]
    print("Wider replay stopping rule", mode)
    evaluate(collect(*args, tasks=DEV+tasks, mode=mode), tasks)
