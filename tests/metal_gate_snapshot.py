"""A public KV snapshot is bound to the selected Metal gate pipeline."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine


def verify(path):
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("0", "1"):
            snapshot = Path(tmp) / mode

            def load(setting, snapshot=snapshot):
                with (
                    patch.dict(os.environ, SLIE_METAL_TENSOR_GATE_128=setting),
                    Engine(
                        path,
                        backend="metal",
                        public_prefix=" hello" * 256,
                        slots=512,
                        public_snapshot=snapshot,
                    ) as engine,
                ):
                    return engine.snapshot_restored

            if load(mode) is not False:
                raise AssertionError("unexpected restore")
            try:
                load(str(1 - int(mode)))
            except (ValueError, RuntimeError) as error:
                if "snapshot identity mismatch" not in str(error):
                    raise
            else:
                raise AssertionError("wrong gate restored")
            if load(mode) is not True:
                raise AssertionError("matching gate restore failed")
            print(
                "gate", mode, "cross-mode rejected, matching mode restored", flush=True
            )


if __name__ == "__main__":
    with patch.dict(os.environ, SLIE_METAL_COMPUTE="fp16", SLIE_METAL_MATMUL="1"):
        verify(sys.argv[1])
