"""Public importable bridge for `exact_numerics/showcases/03-ed10-bias-cycle/verify_ed10_cycle.py`."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

_TARGET = Path(__file__).resolve().parent / "showcases" / "03-ed10-bias-cycle" / "verify_ed10_cycle.py"


def _load_ed10_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_exact_numerics_ed10_cycle_impl", _TARGET)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load ED10 showcase module at {_TARGET}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_IMPL = _load_ed10_module()
for _name in dir(_IMPL):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_IMPL, _name)

__all__ = sorted(k for k in globals() if not k.startswith("_"))
