"""Compare paired original-parent assessments with a matched zero edit."""


def attribution(measured, converted, *, parent, candidate, control, inputs):
    """Aggregate only. A transfer signal cannot override any assessment failure."""
    for result,digest in ((measured,candidate),(converted,control)):
        if (result["inputs"] != inputs or result["models"]["parent"] != parent
                or result["models"]["candidate"] != digest
                or result["models"]["original"] != measured["models"]["original"]):
            raise ValueError("unmatched conversion comparison")
    if ("first_token" in measured) != ("first_token" in converted):
        raise ValueError("unmatched scoring levels")
    levels = {}
    for field in ("comparisons","first_token"):
        if field not in measured:
            continue
        modes = {}
        for mode in ("plain","catalog"):
            groups = {}
            for group in ("repair","retention","held_out"):
                def rows(report,role):
                    return report[field][role][mode][group]
                edited = rows(measured,"parent")
                if not edited:
                    raise ValueError("empty comparison")
                stats = dict(gained=0, conversion_matched=0, credited=0, lost=0)
                for (a,b),(c,d),(o,e),(p,f) in zip(
                        edited,rows(converted,"parent"),rows(measured,"original"),
                        rows(converted,"original"),strict=True):
                    if (any(type(v) is not bool for v in (a,b,c,d,o,e,p,f))
                            or a!=c or o!=p or b!=e or d!=f or
                            (parent==measured["models"]["original"] and a!=o)):
                        raise ValueError("inconsistent paired outcomes")
                    stats["lost"] += int(a and not b)
                    if b and not a:
                        stats["gained"] += 1
                        stats["conversion_matched" if d else "credited"] += 1
                groups[group] = stats
            modes[mode] = groups
        levels[field] = modes
    sufficient = all(groups[group]["credited"]>0 for modes in levels.values()
                     for groups in modes.values() for group in ("repair","held_out"))
    return dict(levels=levels, sufficient=sufficient)
