"""Real CPU checkpoint, synthetic intake and isolated candidate training."""
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment
from slie_cpp.intake import BitSkill, _snapshot_failure
from unittest.mock import patch

cli, fit, model = sys.argv[1:]
with Engine(model, q8=False) as engine, tempfile.TemporaryDirectory() as tmp:
    d = Deployment(engine, "lab", mode="manual")
    options = dict(scope="lab", expires=time.time()+300, consent=True)
    key = d.collect_bit_skill(BitSkill.EXCLUSIVE, cli, **options)
    try:
        d.collect_bit_skill(BitSkill.OVERLAP, cli, **options)
    except ValueError as exc:
        if str(exc) != "no reproduced error":
            raise
    else:
        raise AssertionError("accepted a correct completion")
    path = Path(tmp)/"test.slie"
    candidate = d.fit(fit, model, path, [key], epochs=1, requested=True)
    assert path.is_file() and candidate.parent == BASE and candidate.sources == (key,)
    assert d._active == (0, BASE) and len(d._records) == 1
    print("Frozen XOR error reproduced, correct overlap excluded, one temporary candidate fitted")

    # The 32-bit mask fails on 1 << 32. Only canonical synthetic solutions
    # enter the private buffer, and nothing is added to the active version.
    expected = {
        BitSkill.EXCLUSIVE: ("^",b" (earlier ^ later) & 0xFFFFFFFF"),
        BitSkill.UNION: ("|",b" (earlier & later) | (later & earlier)"),
        BitSkill.OVERLAP: ("&",b" earlier | later"),
    }
    for skill,pair in expected.items():
        with patch("slie_cpp.intake._snapshot_failure",wraps=_snapshot_failure) as verify:
            record = d.collect_bit_skill(skill,cli,snapshots=True,**options)
            assert [call.args for call in verify.call_args_list]==[pair,pair]
        assert record!=key and d._records[record].verified
    assert len(d._records)==4 and d._active==(0,BASE)
    print("Verified all three snapshot failures including the incorrect OR for overlap")
