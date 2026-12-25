"""Track retention and transfer through two independent last-block corrections."""
import sys
if __package__:
    from .broad_replay import FRESH, CONFIRM
    from .final_down_trial import collect, correct
else:
    from broad_replay import FRESH, CONFIRM
    from final_down_trial import collect, correct

# Three previous development gains and one previous confirmation gain.
OLD = [FRESH[i] for i in (1, 2, 5)] + [CONFIRM[4]]
NEW = [
    ("|", "busy_ports", "inbound", "outbound", "Mark each port active in at least one direction."),
    ("|", "lit_any", "dawn", "dusk", "Return all bits that were set at either time, including both."),
    ("|", "either_flag", "local", "remote", "Include a flag if at least one mask contains it."),
    ("|", "any_vote", "lane_a", "lane_b", "Combine votes by keeping all positions with one or more set bits."),
    ("^", "one_way", "inbound", "outbound", "Mark each port active in exactly one direction."),
    ("^", "changed", "dawn", "dusk", "Return the bits whose values changed between readings."),
    ("^", "unique_flag", "local", "remote", "Return only the non-overlapping parts of these two masks."),
    ("^", "split_vote", "lane_a", "lane_b", "Keep only positions where the votes differ."),
    ("&", "two_way", "inbound", "outbound", "Mark each port active in both directions."),
    ("&", "lit_both", "dawn", "dusk", "Return all bits that were set at both times."),
    ("&", "matching_flag", "local", "remote", "Return only the overlapping parts of these two masks."),
    ("&", "double_vote", "lane_a", "lane_b", "Keep only positions where both votes are one."),
    ("+", "items", "open_count", "closed_count", "Return the sum of the two counts."),
    ("-", "shortfall", "goal", "actual", "Subtract actual from goal."),
    ("*", "cell_count", "height", "width", "Multiply height by width."),
    ("%", "slot", "serial", "slots", "Return serial modulo slots."),
]


def evaluate(raw):
    records = [line.split(" ")[1:] for line in raw.splitlines() if line.startswith("PRED ")]
    if len(records) != len(OLD+NEW) or any(len(row)!=3 for row in records):
        raise ValueError("incomplete cycle")
    results = []
    for task, record in zip(OLD+NEW, records):
        answers = [bytes.fromhex(x).decode(errors="replace") for x in record]
        hits = [correct(task, answer) for answer in answers]
        print(task[1], "".join(str(int(x)) for x in hits), repr(answers))
        results.append(hits)
    old, fresh = results[:len(OLD)], results[len(OLD):]
    if not all(not x and y for x,y,_ in old):
        raise ValueError("first update did not reproduce earlier gains")
    retained = sum(z for _,_,z in old)
    print("Previous gains retained", retained, "/", len(old))
    for i, name in enumerate(("OR", "XOR", "AND", "arithmetic")):
        group = fresh[i*4:i*4+4]
        print(name, [sum(col) for col in zip(*group)])
    print("Fresh totals", [sum(col) for col in zip(*fresh)])
    losses = sum((x or y) and not z for x,y,z in fresh)
    gains = sum(not x and not y and z for x,y,z in fresh[:4])
    passed = retained == len(old) and not losses and gains > 0
    print("New OR gains", gains, "fresh losses", losses, "passes screen" if passed else "reject")
    return passed


if __name__ == "__main__":
    evaluate(collect(*sys.argv[1:], tasks=OLD+NEW, mode="--cycle"))
