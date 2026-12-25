"""Use the shared non-executing checker when running research scripts locally."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.bit_witness import Verdict,check

__all__ = ["Verdict","check"]
