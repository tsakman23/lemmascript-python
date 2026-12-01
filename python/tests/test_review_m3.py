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


# 2. A `match` capture is an assignment: it may not rebind the list a loop iterates (Python keeps
# iterating the original list, the model would re-read the variable), nor keep a narrowing alive.
UNION = ("from dataclasses import dataclass\nfrom typing import Optional\n\n\n@dataclass(frozen=True)\nclass Box:\n"
         "    items: list[int]\n    v: Optional[int]\n\n\n@dataclass(frozen=True)\nclass Nothing:\n    pass\n\n\n"
         "Thing = Box | Nothing\n\n\n")  # 18 lines


@pytest.mark.parametrize("loop", ["for x in xs:", "for i, x in enumerate(xs):"])
def test_match_capture_cannot_rebind_the_iterated_list(loop: str) -> None:
    src = UNION + ("def f(t: Thing) -> int:\n    xs = [7]\n    n = 0\n    " + loop + "\n        n = n + 1\n"
                   "        match t:\n            case Box(items=xs):\n                pass\n"
                   "            case Nothing():\n                pass\n    return n\n")
    rejects(src, "'xs' is reassigned inside a loop over it", 25)


@pytest.mark.parametrize(("body", "message", "line"), [
    # every other binding form inside a loop over `xs`
    ("        xs = [1]\n", "'xs' is reassigned inside a loop over it", 22),
    ("        xs: list[int] = [1]\n", "'xs' is reassigned inside a loop over it", 22),
    ("        a, xs = 1, [2]\n", "'xs' is reassigned inside a loop over it", 22),
    ("        for xs in [[1]]:\n            pass\n", "'xs' is reassigned inside a loop over it", 22),
    ("        xs += [1]\n", "'xs' is modified inside a loop over it", 22),
    ("        ys = [xs for xs in [[1]]]\n", "comprehension variable 'xs' shadows an existing name", 22),
])
def test_no_binding_form_rebinds_the_iterated_list(body: str, message: str, line: int) -> None:
    src = UNION + "def f(t: Thing) -> int:\n    xs = [7]\n    for x in xs:\n" + body + "    return 0\n"
    rejects(src, message, line)


def test_iterated_list_cannot_be_bound_even_past_the_syntactic_check() -> None:
    # Defence in depth: the binding itself is checked too, not only the loop's syntactic pre-scan.
    from lemmascript_python import lower
    real = lower.FunctionLowerer.not_reassigned
    lower.FunctionLowerer.not_reassigned = lambda self, name, body: None  # type: ignore[method-assign]
    try:
        src = UNION + ("def f(t: Thing) -> int:\n    xs = [7]\n    for x in xs:\n        match t:\n"
                       "            case Box(items=xs):\n                pass\n            case Nothing():\n"
                       "                pass\n    return 0\n")
        rejects(src, "'xs' is reassigned inside a loop over it", 23)
    finally:
        lower.FunctionLowerer.not_reassigned = real  # type: ignore[method-assign]


def test_match_capture_ends_a_narrowing() -> None:
    src = UNION + ("def f(t: Thing, o: Optional[int]) -> int:\n    if o is None:\n        return 0\n    match t:\n"
                   "        case Box(v=o):\n            pass\n        case Nothing():\n            pass\n"
                   "    return o + 1\n")
    rejects(src, "Optional[int]", 27)


def test_match_capture_in_a_loop_ends_a_narrowing_at_the_loop_head() -> None:
    src = UNION + ("def f(t: Thing, o: Optional[int]) -> int:\n    if o is None:\n        return 0\n    n = 0\n"
                   "    while n < 3:\n        n = n + o\n        match t:\n            case Box(v=o):\n"
                   "                pass\n            case Nothing():\n                pass\n    return n\n")
    rejects(src, "Optional[int]", 24)


@needs_dafny
def test_loop_rebind_reproducer_no_longer_verifies(tmp_path: Path) -> None:
    src = UNION.replace("    v: Optional[int]\n", "") + (
        "def count(t: Thing) -> int:\n    #@ requires isinstance(t, Box) and len(t.items) == 5\n"
        "    #@ ensures result == 5\n    xs = [7]\n    n = 0\n    for i, x in enumerate(xs):\n"
        "        #@ invariant n == i\n        #@ decreases 5 - i\n"
        "        #@ invariant (i == 0 and len(xs) == 1) or len(xs) == 5\n        match t:\n"
        "            case Box(items=xs):\n                n = n + 1\n            case Nothing():\n"
        "                n = n + 1\n    return n\n")
    ok, out = check(src, tmp_path)
    assert not ok and "reassigned inside a loop over it" in out, out


# 3. CPython compiles the whole file before running it; whatever its compiler refuses (beyond the
# parser) is rejected with Python's own message and location, never translated.
ENUM = "from enum import Enum\n\n\nclass Color(Enum):\n    RED = 1\n    BLUE = 2\n\n\n"  # 8 lines


@pytest.mark.parametrize(("src", "message", "line"), [
    (ENUM + "def f(c: Color) -> int:\n    match c:\n        case _:\n            return 0\n"
     "        case Color.RED:\n            return 1\n", "wildcard makes remaining patterns unreachable", 11),
    ("def f(a: int, a: int) -> int:\n    return a\n", "duplicate argument 'a' in function definition", 1),
    ("def f(a: int) -> int:\n    return a\n\n\nbreak\n", "'break' outside loop", 5),
])
def test_what_cpython_refuses_to_compile_is_rejected(src: str, message: str, line: int) -> None:
    rejects(src, "Python refuses to compile this file: " + message, line)


def test_a_wildcard_case_must_be_last_also_without_the_compile_check() -> None:
    # Defence in depth: the match lowering checks it too (it would otherwise reorder the cases).
    from lemmascript_python import extract as ex
    real = ex._compile_check
    ex._compile_check = lambda source, filename: None  # type: ignore[assignment]
    try:
        rejects(ENUM + "def f(c: Color) -> int:\n    match c:\n        case _:\n            return 0\n"
                "        case Color.RED:\n            return 1\n", "'case _' must be the last case", 11)
    finally:
        ex._compile_check = real  # type: ignore[assignment]


# 5. An expected tuple type describes the value being built: it reaches the branches of a conditional,
# not its condition, nor an operand of `==` / `in` (where `[3, 4]` stays a list).
@needs_dafny
def test_tuple_expected_type_stays_out_of_conditions(tmp_path: Path) -> None:
    src = ("def f(xs: list[int]) -> tuple[int, int]:\n    #@ ensures xs == [3, 4] ==> result == (1, 2)\n"
           "    t: tuple[int, int] = (1, 2) if [3, 4] == xs else (5, 6)\n    return t\n\n\n"
           "def g(xs: list[int]) -> tuple[int, int]:\n    #@ ensures result == (len(xs), 2) or result == (5, 6)\n"
           "    return (len(xs), 2) if [3, 4] == xs else (5, 6)\n\n\n"
           "def h(x: int) -> tuple[int, int]:\n    #@ ensures (x == 3) == (result == (1, 2))\n"
           "    return (1, 2) if x in [3, 4] and x != 4 else (5, 6)\n")
    ok, out = check(src, tmp_path)
    assert ok, out
    dfy = (tmp_path / "t.dfy.gen").read_text()
    assert "([3, 4] == xs)" in dfy and "(x in [3, 4])" in dfy, dfy


# 6. Literal values, enum members and union arms become Dafny constructors, so they may not take a
# name the engine's model already defines (the preamble's `Option` has `None` and `Some`).
@pytest.mark.parametrize(("src", "message", "line"), [
    ('from typing import Literal\n\nMode = Literal["None", "Some"]\n\n\ndef f(m: Mode) -> bool:\n    return True\n',
     "Literal value 'None' is reserved by the LemmaScript engine", 3),
    ('from typing import Literal\n\nMode = Literal["a", "Some"]\n\n\ndef f(m: Mode) -> bool:\n    return True\n',
     "Literal value 'Some' is reserved by the LemmaScript engine", 3),
    ('from typing import Literal\n\n\ndef f(m: Literal["Option", "b"]) -> bool:\n    return True\n',
     "Literal value 'Option' is reserved by the LemmaScript engine", 4),
    ('from typing import Literal\n\nMode = Literal["FloorDiv"]\n\n\ndef f(m: Mode) -> bool:\n    return True\n',
     "Literal value 'FloorDiv' is reserved by the LemmaScript engine", 3),
    ("from enum import Enum\n\n\nclass M(Enum):\n    A = 1\n    Some = 2\n\n\ndef f(m: M) -> bool:\n    return True\n",
     "'Some' is reserved by the LemmaScript engine", 6),
    ("from dataclasses import dataclass\n\n\n@dataclass(frozen=True)\nclass Some:\n    x: int\n\n\n"
     "def f(s: Some) -> bool:\n    return True\n", "'Some' is reserved by the LemmaScript engine", 5),
])
def test_constructor_names_reserved_by_the_engine(src: str, message: str, line: int) -> None:
    rejects(src, message, line)


def test_constructor_names_are_also_checked_at_module_level() -> None:
    # Defence in depth: a reserved constructor name is rejected even if it reached the type table.
    from lemmascript_python import pytypes
    real = pytypes._reserved_literal_value
    pytypes._reserved_literal_value = lambda node: None  # type: ignore[assignment]
    try:
        rejects('from typing import Literal\n\nMode = Literal["None", "a"]\n\n\ndef f(m: Mode) -> bool:\n'
                "    return True\n", "'None' (a value of 'Mode') is reserved by the LemmaScript engine", 3)
    finally:
        pytypes._reserved_literal_value = real  # type: ignore[assignment]
