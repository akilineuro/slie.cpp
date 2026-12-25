"""Small independent adapter files and exact output rows for tied and untied models."""
import hashlib
from pathlib import Path
from struct import pack
import subprocess
import sys
import tempfile

from gguf_fixture import fixture, string

cli, merge = sys.argv[1:]
a = [1., 2., 3., 4., 0., 1., 0., -1.]
b = [1., 2., -1., 1., 0., -1.]


def sha(data):
    return hashlib.sha256(data).digest()


def adapter(source, a=a, b=b):
    payload = (pack("<8sIIIf", b"SLIEOUT1", 4, 3, 2, 3.) + sha(source) + bytes(64)
               + pack("<14f", *a, *b))
    return payload + sha(payload)


def weights(path, name, count=12):
    output = subprocess.check_output([cli, "weights", path, name, "0", str(count)], text=True)
    return [float(line.split()[1]) for line in output.splitlines()[1:]]


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    model, head, output = root/"base", root/"adapter", root/"new"

    def run(fmt="mixed", valid=True, dest=output, *, down=False):
        r = subprocess.run([merge,model,head,dest,*(["--final-down"] if down else []),"--format",fmt], capture_output=True, text=True)
        assert not list(root.glob(".slie-merge-*"))
        if not valid:
            assert r.returncode == 1 and r.stderr.startswith("slie-merge:") and not r.stdout, r
            return
        assert r.returncode == 0, r
        info = dict(line.split("\t") for line in r.stdout.splitlines())
        assert info["gguf_sha256"] == sha(dest.read_bytes()).hex()
        assert info["adapter_id"] == head.read_bytes()[-32:].hex()
        assert dest.stat().st_mode & 0o077 == 0

    for tied in [True, False]:
        source = fixture(tied=tied, overrides={"slie.merge.format":pack("<I",8)+string("earlier"),
                                                "example.note":pack("<I",8)+string("unchanged")})
        model.write_bytes(source)
        nonlinear = (pack("<8sIIIf",b"SLIEPOS1",4,3,1,1.)+sha(source)+bytes(64)
                     +pack("<7f",1.,2.,3.,4.,0.,1.,0.))
        head.write_bytes(nonlinear+sha(nonlinear))
        run(valid=False)
        assert not output.exists()
        signed = (pack("<8sIIIf",b"SLIESGN1",4,3,1,1.)+sha(source)+bytes(64)
                  +pack("<7f",1.,2.,3.,4.,0.,-1.,0.))
        head.write_bytes(signed+sha(signed))
        run(valid=False)
        assert not output.exists()
        head.write_bytes(adapter(source))
        run(valid=False,down=True)
        parent = bytes(range(32))
        update = (pack("<8sIIIf", b"SLIEFFN1",6,4,2,2.) + sha(source) + bytes(32)+parent
                  + pack("<20f",*range(1,13),*range(-4,4)))
        head.write_bytes(update+sha(update))
        run(valid=False)
        run("head-q8",False,down=True)
        run("down-q8",False,down=True)
        run("q8_0",False,down=True)
        assert not output.exists()
        for fmt in ("mixed","f32"):
            run(fmt,down=True)
            name = "blk.0.ffn_down.weight"
            expected_down = [-1+(2*i-4)*(j+1)+(2*i-3)*(j+7) for i in range(4) for j in range(6)]
            assert weights(output,name,24)==expected_down
            assert weights(output,"token_embd.weight")==list(range(12))
            assert weights(output,"blk.0.ffn_up.weight",24)==[-1]*24
            if tied:
                assert string("output.weight") not in output.read_bytes()
            else:
                assert weights(output,"output.weight")==[-1]*12
            meta = subprocess.check_output([cli,"inspect",output,"--metadata"],text=True)
            assert f"slie.merge.tensor\t{name}\n" in meta and parent.hex() in meta
            run(fmt,False,down=True)
            run(fmt,False,model,down=True)
            assert model.read_bytes()==source
            output.unlink()
        head.write_bytes(adapter(source))
        expected = [(4*i+j if tied else -1) + 1.5 * (b[2*i]*a[j]+b[2*i+1]*a[4+j])
                    for i in range(3) for j in range(4)]
        for fmt in ["mixed", "f32"]:
            run(fmt)
            merged = output.read_bytes()
            assert weights(output,"output.weight") == expected
            assert weights(output,"token_embd.weight") == list(range(12))
            meta = subprocess.check_output([cli,"inspect",output,"--metadata"],text=True)
            assert f"slie.merge.format\t{fmt}\n" in meta and "example.note\tunchanged" in meta
            assert sha(source).hex() in meta and "earlier" not in meta
            run(fmt, False)
            run(fmt, False, model)
            assert output.read_bytes() == merged and model.read_bytes() == source
            output.unlink()
        for fmt in ("invalid","q8_0","head-q8","down-q8"):
            run(fmt,False)
            assert not output.exists()

    output.symlink_to(root/"nonexistent")
    run(valid=False)
    assert output.is_symlink() and not output.exists()
    output.unlink()
    head.write_bytes(adapter(source, a=[3e38]*8, b=[3e38]*6))
    run(valid=False)
    assert not output.exists()
    for changes in ({"split.count":pack("<II",4,2)}, {"general.architecture":pack("<I",8)+string("other")}):
        source = fixture(overrides=changes)
        model.write_bytes(source)
        head.write_bytes(adapter(source))
        run(valid=False)
        assert not output.exists()
    model.write_bytes(fixture())
    run(valid=False)
    assert not output.exists()
print("Exact tied and separate merges, metadata retention and create-only failures passed")
