"""How Dafny's Python backend spells a Dafny identifier."""
from __future__ import annotations

import builtins
import keyword
import re

_NON_IDENT = re.compile(r"[^A-Za-z0-9_'?]")


def python_candidates(dafny_name: str) -> list[str]:
    """Names Dafny's Python backend may give a Dafny identifier.

    It doubles underscores (``floor_div`` → ``floor__div``) and appends ``_``
    to names that clash with Python keywords and builtins (``sorted`` →
    ``sorted_``). The mangled spelling is tried first: it is unambiguous,
    because a doubled-underscore source name would itself be doubled again.
    """
    mangled = dafny_name.replace("_", "__")
    out = [mangled, mangled + "_", dafny_name, dafny_name + "_"]
    if keyword.iskeyword(mangled) or hasattr(builtins, mangled):
        out.insert(0, mangled + "_")
    return list(dict.fromkeys(out))


def dafny_ident(name: str) -> str:
    """lsc's spelling of a constructor named by an arbitrary string (a
    ``Literal`` value): every character outside ``[A-Za-z0-9_'?]`` becomes
    ``_``. Reserved-word escapes are only known from ``emittedNames``."""
    return _NON_IDENT.sub("_", name)
