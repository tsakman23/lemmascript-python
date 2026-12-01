"""Regression tests for the findings of the adversarial M3 soundness review.

Each "unsound" case was confirmed to verify in Dafny while Python returned a
different result (or raised); each must now be rejected or translated
faithfully. The "reject-gap" cases were accepted by the frontend and then
failed later (in Dafny, in emission, or not at all while CPython refuses them);
each must now be rejected with a located error.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from conftest import LSC, extract, fn, has_dafny, run_lsc
from lemmascript_python.errors import UnsupportedError

needs_dafny = pytest.mark.skipif(not has_dafny() or not Path(LSC[0]).exists(),
                                 reason="needs dafny on PATH and lsc (npm ci)")


def rejects(src: str, message: str, line: int | None = None) -> None:
    with pytest.raises(UnsupportedError) as exc:
        extract(src)
    assert message in str(exc.value), str(exc.value)
    if line is not None:
        assert exc.value.line == line, exc.value


def check(src: str, tmp_path: Path) -> tuple[bool, str]:
    """`lsc check` on ``src``: whether it verified, and the output."""
    (tmp_path / "t.py").write_text(src)
    r = run_lsc(["check", "--backend=dafny", "t.py"], tmp_path)
    return r.returncode == 0, r.stdout + r.stderr


def V(n: str) -> dict[str, Any]:
    return {"kind": "var", "name": n}


def LEN(n: str) -> dict[str, Any]:
    return {"kind": "field", "obj": V(n), "field": "length"}


def LAST(n: str) -> dict[str, Any]:
    return {"kind": "binop", "op": "-", "left": LEN(n), "right": {"kind": "num", "value": 1}}


# 1 and 4. `pop()` is an ordinary checked read of the last element plus a shrinking slice, so its
# value has exactly the element type (also an optional one) and an empty list must be proven impossible.
def test_pop_is_a_checked_last_element_read_and_a_slice() -> None:
    b = fn("def f(xs: list[int]) -> int:\n    #@ requires len(xs) > 0\n    ys = list(xs)\n    v = ys.pop()\n"
           "    return v\n")["body"]
    assert b[1] == {"kind": "let", "name": "v", "mutable": False, "tsType": "int", "type": {"kind": "int"},
                    "init": {"kind": "index", "obj": V("ys"), "idx": LAST("ys")}, "line": 4}
    assert b[2] == {"kind": "assign", "target": "ys", "line": 4,
                    "value": {"kind": "call", "fn": {"kind": "field", "obj": V("ys"), "field": "slice"},
                              "args": [{"kind": "num", "value": 0}, LAST("ys")]}}


def test_pop_statement_still_reads_the_last_element() -> None:
    b = fn("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    ys.pop()\n    return 0\n")["body"]
    assert b[1]["kind"] == "let" and b[1]["init"] == {"kind": "index", "obj": V("ys"), "idx": LAST("ys")}
    assert b[2]["kind"] == "assign" and b[2]["target"] == "ys"


def test_pop_of_an_optional_element_has_the_optional_type() -> None:
    b = fn("from typing import Optional\ndef f(xs: list[Optional[int]]) -> bool:\n    #@ requires len(xs) > 0\n"
           "    ys = list(xs)\n    x = ys.pop()\n    return x is None\n")["body"]
    assert b[1]["type"] == {"kind": "optional", "inner": {"kind": "int"}}
    assert b[1]["init"]["kind"] == "index"


@pytest.mark.parametrize(("src", "message", "line"), [
    ("def f(xs: list[int]) -> int:\n    #@ requires len(xs) > 0\n    v = xs.pop()\n    return v\n",
     "cannot modify parameter 'xs' in place", 3),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    for y in ys:\n        ys.pop()\n    return 0\n",
     "'ys' is modified inside a loop over it", 4),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    for i, y in enumerate(ys):\n        v = ys.pop()\n"
     "    return 0\n", "'ys' is modified inside a loop over it", 4),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    zs = ys\n    ys.pop()\n    return 0\n",
     "it cannot be shared", 3),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    return ys.pop()\n",
     "'pop()' is supported only as", 3),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    v = ys.pop() + 1\n    return v\n",
     "'pop()' is supported only as", 3),
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    v = ys.pop(0)\n    return v\n",
     "'pop(i)' is not supported yet", 3),
])
def test_pop_keeps_the_aliasing_rules(src: str, message: str, line: int) -> None:
    rejects(src, message, line)


POP_OPT = """from typing import Optional


def last_is_none(xs: list[Optional[int]]) -> bool:
    #@ requires len(xs) > 0
    #@ ensures not result
    ys = list(xs)
    x = ys.pop()
    return x is None
"""

POP_EMPTY = """from typing import Optional


def pop_empty() -> int:
    #@ ensures result == 0
    ys: list[Optional[int]] = []
    ys.pop()
    return 0
"""


@needs_dafny
@pytest.mark.parametrize("src", [POP_OPT, POP_EMPTY], ids=["last_is_none", "pop_empty"])
def test_pop_on_optional_elements_no_longer_verifies_a_false_contract(src: str, tmp_path: Path) -> None:
    ok, out = check(src, tmp_path)
    assert not ok, out
    assert "verified, 0 errors" not in out and "Dafny program verifier finished" in out, out


@needs_dafny
def test_pop_on_optional_elements_verifies_the_true_contract(tmp_path: Path) -> None:
    src = POP_OPT.replace("#@ ensures not result", "#@ ensures result == (xs[len(xs) - 1] is None)")
    ok, out = check(src, tmp_path)
    assert ok, out


@needs_dafny
def test_pop_into_an_optional_target(tmp_path: Path) -> None:
    src = ("from typing import Optional\n\n\ndef g(xs: list[int]) -> bool:\n    #@ requires len(xs) > 1\n"
           "    #@ ensures result\n    ys = list(xs)\n    o: Optional[int] = ys.pop()\n    p: Optional[int] = None\n"
           "    p = ys.pop()\n    return o is not None and p is not None\n")
    ok, out = check(src, tmp_path)
    assert ok, out
    ok, out = check(src.replace("len(xs) > 1", "len(xs) > 0"), tmp_path)
    assert not ok, out  # the second pop may see an empty list


# 1b. The engine reads `let o: T | undefined = xs[i]` as JavaScript's unchecked index (None when out
# of range). Python raises IndexError, so a list element stored into an `Optional` local is read
# into a local of the element type first, where the index is checked.
def test_list_element_into_an_optional_local_is_read_checked() -> None:
    b = fn("from typing import Optional\ndef f(xs: list[int]) -> bool:\n    o: Optional[int] = xs[0]\n"
           "    return o is None\n")["body"]
    assert b[0]["kind"] == "let" and b[0]["type"] == {"kind": "int"} and b[0]["init"]["kind"] == "index"
    assert b[1]["kind"] == "let" and b[1]["name"] == "o" and b[1]["init"] == V(b[0]["name"])


@needs_dafny
@pytest.mark.parametrize("src", [
    "from typing import Optional\n\n\ndef f() -> bool:\n    #@ ensures result\n    ys: list[int] = []\n"
    "    o: Optional[int] = ys.pop()\n    return o is None\n",
    "from typing import Optional\n\n\ndef f(xs: list[int]) -> bool:\n    #@ ensures result == (len(xs) <= 5)\n"
    "    o: Optional[int] = xs[5]\n    return o is None\n",
], ids=["pop", "index"])
def test_out_of_range_read_into_an_optional_local_does_not_verify(src: str, tmp_path: Path) -> None:
    ok, out = check(src, tmp_path)
    assert not ok and "index out of range" in out, out
