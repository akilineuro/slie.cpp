from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
try:
    from slie_cpp.adapter_slots import set_adapter_slots
finally:
    sys.path.pop(0)


class AdapterSlots(TestCase):
    def test_missing_library_and_invalid_configuration(self):
        engine = SimpleNamespace(_stage_lock=Lock(),_lock=Lock(),_lib=SimpleNamespace())
        for value in (0,1,4,True,2.,None,"3"):
            with self.assertRaises(ValueError):
                set_adapter_slots(engine,value)
        with self.assertRaises(RuntimeError):
            set_adapter_slots(engine,3)
        self.assertFalse(engine._lock.locked() or engine._stage_lock.locked())

    def test_native_rejection(self):
        call = Mock(return_value=-1)
        engine = SimpleNamespace(_stage_lock=Lock(),_lock=Lock(),_ptr=17,
                                 _lib=SimpleNamespace(slie_set_adapter_slots=call),
                                 _error=lambda:"busy")
        with self.assertRaisesRegex(ValueError,"busy"):
            set_adapter_slots(engine,3)
        call.assert_called_once_with(17,3)
        self.assertFalse(engine._lock.locked() or engine._stage_lock.locked())
        call.return_value = 0
        set_adapter_slots(engine,2)
        call.assert_called_with(17,2)
