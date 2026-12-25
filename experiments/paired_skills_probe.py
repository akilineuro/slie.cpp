"""Post-fit diagnosis only. Contrast whole line likelihoods on fixed operands."""
from experiments.paired_skills import ROOT, STAGES, panel, read
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores


def diagnose(rows):
    correct, foil = rows
    if len(correct) != 3 or len(foil) != 3 or correct[0][0] != foil[1][0] or correct[1][0] != foil[0][0]:
        raise ValueError("expected opposite two-token answers and newline")
    return dict(margin=sum(x[2]-y[2] for x,y in zip(foil, correct, strict=True)),
                first=correct[0][1] == correct[0][0],
                second_given_first=correct[1][1] == correct[1][0],
                repeat_given_first=correct[1][1] == correct[0][0],
                stop_given_both=correct[2][1] == correct[2][0])


def probe():
    groups = read("design")["panels"]
    output = {}
    for mode, header in (("plain",""), ("recomputed",panel.HEADER)):
        pairs = []
        for key in ("A_new","B_new"):
            for prompt, answer in groups[key]:
                pairs.extend([(header+prompt,answer),(header+prompt,answer[::-1])])
        ids = panel.training(pairs)
        output[mode] = {}
        for stage in STAGES:
            path = panel.MODEL if stage == "original" else ROOT/(stage+".gguf")
            expected = panel.ORIGINAL if stage == "original" else read(stage+"-fit")["digest"]
            if sha(path) != expected:
                raise ValueError("checkpoint changed")
            raw = scores(path, ids, panel.BUILD)
            if sha(path) != expected:
                raise ValueError("checkpoint changed")
            rows = [diagnose(raw[i:i+2]) for i in range(0, len(raw), 2)]
            a,b = rows[:8],rows[8:]
            both = [i for i,(x,y) in enumerate(zip(a,b,strict=True)) if min(x["margin"],y["margin"]) > 0]
            output[mode][stage] = dict(model=expected,A=a,B=b,both_preferred=both)
            print(mode, stage, len(both), [[sum(x[k] for x in side) for k in
                  ("first","second_given_first","repeat_given_first","stop_given_both")]
                  for side in (a,b)], flush=True)
    panel.save(ROOT/"probe.json",output)


if __name__ == "__main__":
    probe()
