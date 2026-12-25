"""Pre-fit checks for repeated binary labels and matched held-out outcomes."""
from collections import Counter
from dataclasses import dataclass
import re
import unicodedata


def atoms(text):
    return tuple(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", text)))


def _cues(words):
    # A binary rule may test either presence or absence. Choose its orientation
    # from repair labels only, then check the unchanged rule on held-out rows.
    return {("length", len(words)), *(("atom", w) for w in words),
            *(("position", i, w) for i, w in enumerate(words))}


def _perfect(rows, label):
    positive = iter(_cues(words) for words, answer in rows if answer == label)
    common = next(positive)
    for features in positive:
        common.intersection_update(features)
    for words, answer in rows:
        if answer != label:
            common.difference_update(_cues(words))
    return common


def _near(a, b):
    if len(a) != len(b):
        return False
    changes = []
    for x, y in zip(a, b):
        if x != y:
            changes.append((x, y))
            if len(changes) > 2:
                return False
    return len(changes) == 1 or (len(changes) == 2 and changes[0] == changes[1][::-1])


def _match(rows, label):
    """Find disjoint pairs without consulting model decisions or row adjacency."""
    right = [i for i, (_, y) in enumerate(rows) if y != label]
    edges = {i: [j for j in right if _near(words, rows[j][0])]
             for i, (words, y) in enumerate(rows) if y == label}
    owners = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in edges:
        augment(i, set())
    return tuple(sorted((i, j) for j, i in owners.items()))


@dataclass(frozen=True)
class Contrast:
    size: int
    pairs: tuple
    cues: tuple
    blockers: tuple

    def summary(self):
        return dict(held_out=self.size, pairs=len(self.pairs), perfect_cues=dict(self.cues),
                    blockers=list(self.blockers))

    def evidence(self, comparisons):
        outcomes = {}
        passed = not self.blockers
        for role in ("original", "parent"):
            outcomes[role] = {}
            for mode in ("plain", "catalog"):
                rows = comparisons[role][mode]["held_out"]
                if len(rows) != self.size:
                    raise ValueError("misaligned contrast evidence")
                wins = losses = kept = 0
                for i, j in self.pairs:
                    before = rows[i][0] and rows[j][0]
                    after = rows[i][1] and rows[j][1]
                    wins += int(after and not before)
                    losses += int(before and not after)
                    kept += int(before and after)
                outcomes[role][mode] = dict(gains=wins, losses=losses, kept=kept)
                passed &= wins > 0 and losses == 0
        return dict(design=self.summary(), outcomes=outcomes), passed


def inspect(repair, held_out):
    """Return None outside the scope of repeated two-label exact answers."""
    labels = Counter(y for _, y in repair)
    if len(labels) != 2 or min(labels.values()) < 2:
        return None
    if any(y not in labels for _, y in held_out):
        return None
    if not held_out or len(repair) + len(held_out) > 1024:
        raise ValueError("invalid contrast panel size")
    train, test = ([(atoms(x), y) for x, y in split] for split in (repair, held_out))
    blockers = []
    if len({x for x, _ in train + test}) != len(train) + len(test):
        blockers.append("repeated_prompt")
    cues = Counter()
    for label in labels:
        rules = _perfect(train, label)
        for words, answer in test:
            if not rules:
                break
            if answer == label:
                rules.intersection_update(_cues(words))
            else:
                rules.difference_update(_cues(words))
        cues.update(feature[0] for feature in rules)
    if cues:
        blockers.append("perfect_single_cue")
    pairs = _match(test, min(labels))
    if len(pairs) < 2 or 2 * len(pairs) != len(test):
        blockers.append("incomplete_counterexamples")
    return Contrast(len(test), pairs, tuple(sorted(cues.items())), tuple(blockers))


def bind(panel):
    if panel.completion is None:
        return None
    groups = {"repair": [], "held_out": []}
    for text, (name, _, _), answer in zip(panel.bank.prompts, panel.targets,
                                          panel.completion.answers, strict=True):
        if name in groups:
            groups[name].append((text, answer))
    return inspect(**groups)
