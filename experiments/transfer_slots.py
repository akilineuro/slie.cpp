"""Run the frozen policies with room for the parent and both children."""
from unittest.mock import patch
from transfer_retry import r, run, save, ROOT
from slie_cpp.adapter_slots import set_adapter_slots


class ThreeVersions(r.c.Engine):
    def __enter__(self):
        engine = super().__enter__()
        try:
            set_adapter_slots(engine,3)
        except Exception:
            engine.close()
            raise
        return engine


if __name__=="__main__":
    files = [__file__,"python/slie_cpp/adapter_slots.py",ROOT/"plan.json"]
    save(ROOT/"capacity.json",{str(p):r.t.digest(p) for p in files})
    with patch.object(r.c,"Engine",ThreeVersions):
        run()
