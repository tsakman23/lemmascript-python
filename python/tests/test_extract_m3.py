"""M3: records, enums, Literal types, unions of frozen dataclasses with `match`,
Optional with narrowing, fixed-arity tuples, Python-faithful negative list
indices and `xs.pop()`.

The Raw IR shapes mirror `lsc extract` on the TypeScript equivalents
(typeDecls entries, record literals with an asserted type, `switch`, strict
`=== undefined`). Each unsupported form is rejected with a located error.
"""
from __future__ import annotations

from typing import Any

import pytest

from conftest import extract, fn
from lemmascript_python.errors import UnsupportedError

DC = "from dataclasses import dataclass\n"
POINT = DC + "@dataclass(frozen=True)\nclass Point:\n    x: int\n    y: int\n"  # lines 1-5
SHAPES = (DC + "@dataclass(frozen=True)\nclass Circle:\n    r: int\n"
          "@dataclass(frozen=True)\nclass Square:\n    s: int\n"
          "Shape = Circle | Square\n")  # lines 1-8
COLOR = "from enum import Enum, auto\nclass Color(Enum):\n    RED = auto()\n    GREEN = auto()\n    BLUE = auto()\n"
OPT = "from typing import Optional\n"


def rejects(src: str, message: str, line: int | None = None) -> None:
    with pytest.raises(UnsupportedError) as exc:
        extract(src)
    assert message in str(exc.value), str(exc.value)
    if line is not None:
        assert exc.value.line == line, exc.value


def V(n: str) -> dict[str, Any]:
    return {"kind": "var", "name": n}


def N(v: int) -> dict[str, Any]:
    return {"kind": "num", "value": v}


def S(v: str) -> dict[str, Any]:
    return {"kind": "str", "value": v}


def B(op: str, left: Any, right: Any) -> dict[str, Any]:
    return {"kind": "binop", "op": op, "left": left, "right": right}


def F(obj: Any, field: str) -> dict[str, Any]:
    return {"kind": "field", "obj": obj, "field": field}


UNDEF = V("undefined")
INT = {"kind": "int"}


def ret(stmt: dict[str, Any]) -> Any:
    assert stmt["kind"] == "return", stmt
    return stmt["value"]


# ── type declarations ────────────────────────────────────────────────

def test_record_styles_become_record_type_decls() -> None:
    env = extract(POINT + "from typing import NamedTuple, TypedDict\n"
                  "class Span(NamedTuple):\n    lo: int\n    hi: int\n"
                  "class Cfg(TypedDict):\n    on: bool\n    xs: list[int]\n"
                  "def f(p: Point, s: Span, c: Cfg) -> int:\n    return p.x\n")
    assert env["module"]["typeDecls"] == [
        {"name": "Point", "kind": "record", "fields": [{"name": "x", "tsType": "int", "type": INT},
                                                       {"name": "y", "tsType": "int", "type": INT}]},
        {"name": "Span", "kind": "record", "fields": [{"name": "lo", "tsType": "int", "type": INT},
                                                      {"name": "hi", "tsType": "int", "type": INT}]},
        {"name": "Cfg", "kind": "record", "fields": [
            {"name": "on", "tsType": "boolean", "type": {"kind": "bool"}},
            {"name": "xs", "tsType": "int[]", "type": {"kind": "array", "elem": INT}}]},
    ]
    assert env["module"]["functions"][0]["params"][0]["type"] == {"kind": "user", "name": "Point"}


def test_enums_and_literals_become_string_unions_of_member_names() -> None:
    env = extract(COLOR + "from typing import Literal\nMode = Literal['a', 'b']\ntype Level = Literal['lo', 'hi']\n"
                  "def f(c: Color, m: Mode, k: Level, q: Literal['x', 'y']) -> int:\n    return 0\n")
    assert env["module"]["typeDecls"] == [
        {"name": "Color", "kind": "string-union", "values": ["RED", "GREEN", "BLUE"]},
        {"name": "Mode", "kind": "string-union", "values": ["a", "b"]},
        {"name": "Level", "kind": "string-union", "values": ["lo", "hi"]},
        {"name": "Literal_x_y", "kind": "string-union", "values": ["x", "y"]},
    ]


def test_inline_literal_reuses_an_alias_with_the_same_values() -> None:
    env = extract("from typing import Literal\nMode = Literal['a', 'b']\n"
                  "def f(m: Literal['a', 'b']) -> Mode:\n    return m\n")
    assert [d["name"] for d in env["module"]["typeDecls"]] == ["Mode"]


def test_union_of_dataclasses_is_a_discriminated_union_on_a_synthetic_tag() -> None:
    env = extract(SHAPES + "def f(s: Shape) -> int:\n    return 0\n")
    # Arms are not standalone records: Dafny would see two constructors named `Circle`.
    assert env["module"]["typeDecls"] == [{
        "name": "Shape", "kind": "discriminated-union", "discriminant": "__lsc_class",
        "variants": [{"name": "Circle", "fields": [{"name": "r", "tsType": "int", "type": INT}]},
                     {"name": "Square", "fields": [{"name": "s", "tsType": "int", "type": INT}]}]}]


@pytest.mark.parametrize("alias", ["Shape = Circle | Square", "Shape = Union[Circle, Square]",
                                   "Shape: TypeAlias = Circle | Square", "type Shape = Circle | Square"])
def test_union_alias_spellings(alias: str) -> None:
    src = ("from typing import Union, TypeAlias\n" + SHAPES.replace("Shape = Circle | Square", alias)
           + "def f(s: Shape) -> bool:\n    return isinstance(s, Circle)\n")
    assert extract(src)["module"]["typeDecls"][0]["kind"] == "discriminated-union"


def test_types_and_optional_tuple_texts() -> None:
    f = fn(POINT + OPT + "def f(a: Optional[int], b: tuple[int, Point], c: list[int | None]) -> int:\n    return 0\n")
    assert [p["tsType"] for p in f["params"]] == ["int | undefined", "[int, Point]", "(int | undefined)[]"]
    assert f["params"][0]["type"] == {"kind": "optional", "inner": INT}  # absent sentinel: undefined
    assert f["params"][1]["type"] == {"kind": "tuple", "elems": [INT, {"kind": "user", "name": "Point"}]}


def test_homogeneous_tuples_stay_tuples() -> None:
    f = fn("def f(t: tuple[int, int]) -> tuple[int, int]:\n    return (t[1], t[0])\n")
    assert f["params"][0]["type"] == {"kind": "tuple", "elems": [INT, INT]}
    assert f["returnTy"] == {"kind": "tuple", "elems": [INT, INT]}


# ── records ──────────────────────────────────────────────────────────

def test_construction_maps_keywords_to_field_order() -> None:
    f = fn(POINT + "def f(a: int) -> Point:\n    return Point(y=a, x=1)\n")
    assert ret(f["body"][0]) == {"kind": "record", "spread": None,
                                 "fields": [{"name": "x", "value": N(1)}, {"name": "y", "value": V("a")}],
                                 "assertedTsType": "Point", "assertedType": {"kind": "user", "name": "Point"}}


def test_field_access_replace_and_equality() -> None:
    f = fn(POINT + "from dataclasses import replace\n"
           "def f(p: Point, q: Point) -> bool:\n    r = replace(p, y=p.x)\n    return r == q\n")
    assert f["body"][0]["init"] == {"kind": "record", "spread": {**V("p"), "freshClone": True},
                                    "fields": [{"name": "y", "value": F(V("p"), "x")}],
                                    "assertedTsType": "Point", "assertedType": {"kind": "user", "name": "Point"}}
    assert ret(f["body"][1]) == B("===", V("r"), V("q"))


def test_dataclasses_module_replace() -> None:
    f = fn(POINT.replace("from dataclasses import dataclass\n", "import dataclasses\n")
           .replace("@dataclass(", "@dataclasses.dataclass(")
           + "def f(p: Point) -> Point:\n    return dataclasses.replace(p, x=0)\n")
    assert ret(f["body"][0])["spread"] == {**V("p"), "freshClone": True}


def test_typeddict_literal_and_key_read() -> None:
    src = ("from typing import TypedDict\nclass Cfg(TypedDict):\n    n: int\n    on: bool\n"
           "def f(c: Cfg) -> Cfg:\n    d: Cfg = {'on': c['on'], 'n': 1}\n    return d\n")
    b = fn(src)["body"]
    assert b[0]["init"]["fields"] == [{"name": "n", "value": N(1)}, {"name": "on", "value": F(V("c"), "on")}]


# ── enums and Literal types ──────────────────────────────────────────

def test_members_and_literal_strings_are_constructors() -> None:
    src = (COLOR + "from typing import Literal\nMode = Literal['a', 'b']\n"
           "def f(c: Color, m: Mode) -> bool:\n    return c is Color.RED and m != 'b'\n")
    assert ret(fn(src)["body"][0]) == B("&&", B("===", V("c"), S("RED")), B("!==", V("m"), S("b")))


def test_literal_string_on_the_left_takes_the_other_sides_type() -> None:
    src = "from typing import Literal\nMode = Literal['a', 'b']\ndef f(m: Mode) -> bool:\n    return 'a' == m\n"
    assert ret(fn(src)["body"][0]) == B("===", S("a"), V("m"))


def test_in_a_literal_list_of_members_compares_each() -> None:
    src = COLOR + "def f(c: Color) -> bool:\n    return c in [Color.RED, Color.BLUE]\n"
    assert ret(fn(src)["body"][0]) == B("||", B("===", V("c"), S("RED")), B("===", V("c"), S("BLUE")))


def test_match_on_an_enum_is_a_switch_with_stacked_or_cases() -> None:
    src = (COLOR + "def f(c: Color) -> int:\n    match c:\n        case Color.RED:\n            return 1\n"
           "        case Color.GREEN | Color.BLUE:\n            return 2\n")
    sw = fn(src)["body"][0]
    assert sw == {"kind": "switch", "expr": V("c"), "discriminant": "", "line": 7, "defaultBody": [],
                  "cases": [{"label": "RED", "body": [{"kind": "return", "value": N(1), "line": 9}]},
                            {"label": "GREEN", "body": [{"kind": "return", "value": N(2), "line": 11}]},
                            {"label": "BLUE", "body": [{"kind": "return", "value": N(2), "line": 11}]}]}


def test_match_without_a_case_for_some_members_spells_them_out_empty() -> None:
    src = (COLOR + "def f(c: Color) -> int:\n    n = 0\n    match c:\n        case Color.RED:\n            n = 1\n"
           "    return n\n")
    sw = fn(src)["body"][1]
    assert [c["label"] for c in sw["cases"]] == ["RED", "GREEN", "BLUE"]
    assert sw["cases"][1]["body"] == [] and sw["defaultBody"] == []


# ── unions and match ─────────────────────────────────────────────────

def test_variant_construction_carries_the_class_tag_and_union_type() -> None:
    f = fn(SHAPES + "def f() -> Shape:\n    return Circle(1)\n")
    assert ret(f["body"][0]) == {"kind": "record", "spread": None,
                                 "fields": [{"name": "__lsc_class", "value": S("Circle")}, {"name": "r", "value": N(1)}],
                                 "assertedTsType": "Shape", "assertedType": {"kind": "user", "name": "Shape"}}


def test_isinstance_is_a_tag_test_that_narrows() -> None:
    f = fn(SHAPES + "def f(s: Shape) -> int:\n    if isinstance(s, Circle):\n        return s.r\n    return s.s\n")
    assert f["body"][0]["cond"] == B("===", F(V("s"), "__lsc_class"), S("Circle"))
    assert ret(f["body"][0]["then"][0]) == F(V("s"), "r")
    assert ret(f["body"][1]) == F(V("s"), "s")  # the early exit leaves the one remaining arm


def test_match_class_patterns_bind_fields() -> None:
    src = (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle(r=radius):\n            return radius\n"
           "        case Square(side):\n            return side\n")
    sw = fn(src)["body"][0]
    assert sw["discriminant"] == "__lsc_class" and sw["expr"] == V("s")
    assert sw["cases"][0]["body"][0] == {"kind": "let", "name": "radius", "mutable": False, "tsType": "int",
                                         "type": INT, "init": F(V("s"), "r"), "line": 11}
    assert sw["cases"][1]["body"][0]["init"] == F(V("s"), "s")


def test_capture_into_a_bound_variable_rebinds_it() -> None:
    src = (SHAPES + "def f(s: Shape) -> int:\n    r = 0\n    match s:\n        case Circle(r=r):\n            pass\n"
           "        case _:\n            pass\n    return r\n")
    b = fn(src)["body"]
    assert b[1]["cases"][0]["body"] == [{"kind": "assign", "target": "r", "value": F(V("s"), "r"), "line": 12}]


def test_match_on_an_expression_binds_it_once() -> None:
    src = SHAPES + "def g() -> Shape:\n    return Circle(1)\ndef f() -> int:\n    match g():\n        case Circle(r=r):\n" \
                   "            return r\n        case _:\n            return 0\n"
    b = fn(src, "f")["body"]
    assert b[0]["kind"] == "let" and b[0]["name"] == "_subject"
    assert b[1]["expr"] == V("_subject") and b[1]["cases"][0]["body"][0]["init"] == F(V("_subject"), "r")


# ── Optional ─────────────────────────────────────────────────────────

def test_none_is_the_undefined_sentinel_and_is_none_is_strict() -> None:
    f = fn(OPT + "def f(x: Optional[int]) -> Optional[int]:\n    if x is None:\n        return None\n    return x + 1\n")
    assert f["body"][0]["cond"] == B("===", V("x"), UNDEF)
    assert ret(f["body"][0]["then"][0]) == UNDEF
    assert ret(f["body"][1]) == B("+", V("x"), N(1))  # narrowed by the early return


def test_narrowing_through_and_conditional_and_implies() -> None:
    f = fn(OPT + "def f(x: Optional[int], y: int | None) -> int:\n"
           "    #@ ensures x is not None ==> result >= x or True\n"
           "    if x is not None and x > 0:\n        return x\n"
           "    return y if y is not None else 0\n")
    assert f["body"][0]["cond"] == B("&&", B("!==", V("x"), UNDEF), B(">", V("x"), N(0)))
    assert ret(f["body"][1])["cond"] == B("!==", V("y"), UNDEF)


def test_truthiness_of_an_always_truthy_optional_is_presence() -> None:
    f = fn(POINT + OPT + "def f(p: Optional[Point]) -> int:\n    if p:\n        return p.x\n    return 0\n")
    assert f["body"][0]["cond"] == B("!==", V("p"), UNDEF)


def test_optional_field_narrowing() -> None:
    src = (DC + OPT + "@dataclass(frozen=True)\nclass It:\n    note: Optional[int]\n"
           "def f(i: It) -> int:\n    if i.note is not None:\n        return i.note\n    return 0\n")
    assert ret(fn(src)["body"][0]["then"][0]) == F(V("i"), "note")


def test_result_narrowing_in_ensures() -> None:
    f = fn(OPT + "def f(x: int) -> Optional[int]:\n    #@ ensures result is not None ==> result > 0\n"
           "    return None\n")
    assert f["ensures"] == [B("==>", B("!==", {"kind": "result"}, UNDEF), B(">", {"kind": "result"}, N(0)))]


# ── tuples ───────────────────────────────────────────────────────────

def test_tuple_literals_indexing_and_unpacking() -> None:
    f = fn("def f(t: tuple[int, bool]) -> tuple[bool, int]:\n    n, b = t\n    return (b, t[-2])\n")
    assert f["body"][0] == {"kind": "let", "name": "n", "mutable": False, "tsType": "int", "type": INT,
                            "init": {"kind": "index", "obj": V("t"), "idx": N(0)}, "line": 2}
    assert ret(f["body"][2]) == {"kind": "arrayLiteral",
                                 "elems": [V("b"), {"kind": "index", "obj": V("t"), "idx": N(0)}]}


def test_unpacking_a_call_binds_the_tuple_once() -> None:
    src = "def g() -> tuple[int, int]:\n    return (1, 2)\ndef f() -> int:\n    a, b = g()\n    return a + b\n"
    b = fn(src, "f")["body"]
    assert b[0]["name"] == "_tuple" and b[0]["type"] == {"kind": "tuple", "elems": [INT, INT]}
    assert b[1]["init"] == {"kind": "index", "obj": V("_tuple"), "idx": N(0)}


def test_tuple_equality_with_a_literal_is_per_slot() -> None:
    f = fn("def f(t: tuple[int, int], a: int) -> bool:\n    return t != (a, 1)\n")
    idx = lambda k: {"kind": "index", "obj": V("t"), "idx": N(k)}  # noqa: E731
    assert ret(f["body"][0]) == {"kind": "unop", "op": "!",
                                 "expr": B("&&", B("===", idx(0), V("a")), B("===", idx(1), N(1)))}


def test_ghost_let_carries_a_structured_tuple_type() -> None:
    f = fn("def f(a: int) -> int:\n    #@ ghost g: tuple[int, int] = (a, a)\n    return a\n")
    assert f["body"][0]["type"] == {"kind": "tuple", "elems": [INT, INT]} and f["body"][0]["tsType"] == "[int, int]"


# ── negative list indices ────────────────────────────────────────────

def from_end(seq: Any, i: Any) -> dict[str, Any]:
    return {"kind": "conditional", "cond": B(">=", i, N(0)), "then": i,
            "else": B("+", F(seq, "length"), i)}


def test_index_that_may_be_negative_counts_from_the_end() -> None:
    f = fn("def f(xs: list[int], i: int) -> int:\n    return xs[i - 1]\n")
    i1 = B("-", V("i"), N(1))
    assert ret(f["body"][0]) == {"kind": "index", "obj": V("xs"), "idx": from_end(V("xs"), i1)}


def test_item_assignment_counts_from_the_end_too() -> None:
    f = fn("def f(xs: list[int], i: int) -> list[int]:\n    ys = list(xs)\n    ys[i] = 0\n    return ys\n")
    w = f["body"][1]["value"]
    assert w["fn"]["field"] == "with" and w["args"][0] == from_end(V("ys"), V("i"))


@pytest.mark.parametrize("body", [
    "    for i in range(len(xs)):\n        s += xs[i]\n",
    "    for i in range(2, len(xs)):\n        s += xs[i] + xs[i // 2] + xs[i % 3]\n",
    "    for i, x in enumerate(xs):\n        s += xs[i] + xs[len(xs) - 1 - i]\n",
    "    s += xs[0] + xs[-1] + xs[n] + xs[len(xs) // 2]\n",
])
def test_known_non_negative_indices_are_read_directly(body: str) -> None:
    src = "def f(xs: list[int], n: int) -> int:\n    #@ type n nat\n    s = 0\n" + body + "    return s\n"
    conds = [e for e in _walk(fn(src)["body"]) if e.get("kind") == "conditional"]
    # Only `len(xs) - 1 - i` may be negative.
    assert all(c["then"] == B("-", B("-", F(V("xs"), "length"), N(1)), V("i")) for c in conds), conds


def test_counter_from_a_possibly_negative_start_is_not_trusted() -> None:
    src = "def f(xs: list[int], a: int) -> int:\n    s = 0\n    for i in range(a, 3):\n        s += xs[i]\n    return s\n"
    assert any(e.get("kind") == "conditional" for e in _walk(fn(src)["body"]))


def test_spec_indices_stay_direct() -> None:
    f = fn("def f(xs: list[int], i: int) -> int:\n    #@ requires 0 < i < len(xs)\n"
           "    #@ ensures result == xs[i - 1]\n    return xs[i - 1]\n")
    assert f["ensures"][0]["right"] == {"kind": "index", "obj": V("xs"), "idx": B("-", V("i"), N(1))}


def _walk(x: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(x, dict):
        out.append(x)
        for v in x.values():
            out.extend(_walk(v))
    elif isinstance(x, list):
        for v in x:
            out.extend(_walk(v))
    return out


# ── pop ──────────────────────────────────────────────────────────────

def test_pop_into_a_name_and_as_a_statement_require_a_non_empty_list() -> None:
    f = fn("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    v = ys.pop()\n    ys.pop()\n    return v\n")
    last = {"kind": "binop", "op": "-", "left": F(V("ys"), "length"), "right": {"kind": "num", "value": 1}}
    popped = {"kind": "index", "obj": V("ys"), "idx": last}  # a checked read: the list must be non-empty
    shrink = {"kind": "call", "fn": F(V("ys"), "slice"), "args": [{"kind": "num", "value": 0}, last]}
    assert f["body"][0]["mutable"] is True
    assert f["body"][1]["init"] == popped
    assert f["body"][2] == {"kind": "assign", "target": "ys", "value": shrink, "line": 3}
    # A statement still reads the element (never the engine's `pop()`, which does nothing on an empty list).
    assert f["body"][3] == {"kind": "let", "name": "_popped", "mutable": False, "tsType": "int", "type": INT,
                            "init": popped, "line": 4}
    assert f["body"][4] == {"kind": "assign", "target": "ys", "value": shrink, "line": 4}


# ── rejections ───────────────────────────────────────────────────────

@pytest.mark.parametrize(("src", "message", "line"), [
    # declarations
    (DC + "@dataclass\nclass P:\n    x: int\n", "mutable records are not supported: only frozen dataclasses", 2),
    (DC + "@dataclass(frozen=True, order=True)\nclass P:\n    x: int\n", "only 'frozen=True' is supported", 2),
    (DC + "@dataclass(frozen=True)\nclass P:\n    x: int = 0\n", "default values are not supported", 4),
    (DC + "@dataclass(frozen=True)\nclass P:\n    x: int\n    def f(self) -> int:\n        return 1\n",
     "methods are not supported in 'P'", 5),
    (DC + "@dataclass(frozen=True)\nclass P:\n    _x: int\n", "names starting with '_' are not supported", 4),
    (POINT + "@dataclass(frozen=True)\nclass Q(Point):\n    z: int\n", "may not inherit from 'Point'", 7),
    ("class C:\n    pass\n", "class 'C' must be a '@dataclass(frozen=True)'", 1),
    ("from enum import IntEnum\nclass E(IntEnum):\n    A = 1\n", "only plain 'Enum' is supported", 2),
    ("from enum import Enum\nclass E(Enum):\n    A = 1\n    B = 1\n", "repeats the value 1", 4),
    ("from enum import Enum, auto\nclass E(Enum):\n    A = 1\n    B = auto()\n", "mixes auto() with explicit", 2),
    ("from enum import Enum\nclass E(Enum):\n    A = True\n", "must be an int or str literal, or auto()", 3),
    ("from enum import Enum\nclass E(Enum):\n    A = 1\n    def f(self) -> int:\n        return 1\n",
     "may only contain members", 4),
    ("from typing import TypedDict\nclass T(TypedDict, total=False):\n    a: int\n", "only total TypedDicts", 2),
    (POINT + "from typing import NamedTuple\nclass N(NamedTuple):\n    a: int\nU = Point | N\n",
     "every arm must be a frozen dataclass, got 'N'", 9),
    (SHAPES + "Other = Circle | Square\n", "'Circle' is already an arm of the union 'Shape'", 9),
    (DC + "Shape = Circle | Square\n@dataclass(frozen=True)\nclass Circle:\n    r: int\n",
     "union 'Shape' uses 'Circle' before it is defined", 2),
    (SHAPES + "def f(c: Circle) -> int:\n    return 0\n", "'Circle' is an arm of the union 'Shape'", 9),
    (SHAPES + "def f(s: Circle | Square) -> int:\n    return 0\n", "name the union to use it", 9),
    ("from typing import Literal\nM = Literal[1, 2]\n", "only string values are supported", 2),
    ("from typing import Literal\nM = Literal['1st']\n", "must start with an ASCII letter", 2),
    ("from typing import Literal\nM = Literal['a', 'a']\n", "lists 'a' twice", 2),
    ("M = int\n", "top-level statement is not supported", 1),
    (OPT + "def f(x: Optional[Optional[int]]) -> int:\n    return 0\n", "an optional of an optional", 2),
    ("def f(t: tuple[int, ...]) -> int:\n    return 0\n", "variable-length tuples", 1),
    ("def f(t: tuple[int]) -> int:\n    return 0\n", "tuples need at least two elements", 1),
    ("def f(x: int) -> int:\n    return x\n" + POINT.replace(DC, ""), "must come before the first function", 4),
    (COLOR + DC + "@dataclass(frozen=True)\nclass RED:\n    x: int\n", "record 'RED' has the name of a constructor", 8),
    (COLOR + "def GREEN() -> int:\n    return 1\n", "function 'GREEN' has the name of a constructor", 6),
    (POINT + "def f(x: int) -> int:\n    Point = 1\n    return x\n", "'Point' names a module-level type", 6),
    # records
    (POINT + "def f(p: Point) -> Point:\n    p.x = 1\n    return p\n", "records are immutable", 7),
    ("from typing import TypedDict\nclass T(TypedDict):\n    a: int\ndef f(t: T) -> T:\n    t['a'] = 1\n    return t\n",
     "records are immutable in the model", 5),
    (POINT + "def f() -> Point:\n    return Point(1)\n", "needs every field; missing 'y'", 7),
    (POINT + "def f() -> Point:\n    return Point(1, x=2)\n", "field 'x' of 'Point' is given twice", 7),
    (POINT + "def f() -> Point:\n    return Point(1, 2, z=3)\n", "'Point' has no field 'z'", 7),
    (POINT + "def f() -> Point:\n    return Point(1, 2, 3)\n", "takes 2 field(s), got 3", 7),
    (POINT + "def f(p: Point) -> int:\n    return p.z\n", "'Point' has no field 'z'", 7),
    ("from typing import NamedTuple\nclass N(NamedTuple):\n    a: int\n    b: int\n"
     "def f(n: N) -> int:\n    return n[0]\n", "a NamedTuple is read by field name", 6),
    ("from typing import NamedTuple\nclass N(NamedTuple):\n    a: int\n    b: int\n"
     "def f(n: N) -> int:\n    a, b = n\n    return a\n", "unpacking a 'N' record is not supported", 6),
    ("from typing import NamedTuple\nfrom dataclasses import replace\nclass N(NamedTuple):\n    a: int\n"
     "def f(n: N) -> N:\n    return replace(n, a=1)\n", "dataclasses.replace needs a frozen dataclass", 6),
    ("from typing import TypedDict\nclass T(TypedDict):\n    a: int\ndef f(t: T) -> int:\n    return t.a\n",
     "a TypedDict has no attributes", 5),
    (POINT + "def f(p: Point) -> bool:\n    return p < p\n", "'<' on 'Point' is not supported", 7),
    (POINT + "def f() -> int:\n    return Point\n", "'Point' is a type", 7),
    # enums and literals
    (COLOR + "def f(c: Color) -> int:\n    return c.value\n", "'.value' of an enum member is not supported", 7),
    (COLOR + "def f() -> Color:\n    return Color(1)\n", "use a member, e.g. 'Color.RED'", 7),
    (COLOR + "def f(c: Color) -> bool:\n    return c < Color.RED\n", "'<' on 'Color' is not supported", 7),
    ("from typing import Literal\nM = Literal['a', 'b']\ndef f() -> M:\n    return 'c'\n",
     "'c' is not a value of 'M'", 4),
    ("def f(x: int) -> int:\n    y = 'a'\n    return x\n", "string values are supported only where a Literal type", 2),
    # unions and match
    (SHAPES + "def f(s: Shape) -> int:\n    return s.r\n", "narrow it with isinstance or match before reading 'r'", 10),
    (SHAPES + "def f(s: Shape) -> bool:\n    return isinstance(s, (Circle, Square))\n", "with a single class", 10),
    (POINT + "def f(p: Point) -> bool:\n    return isinstance(p, Point)\n", "isinstance is supported on a union", 7),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle(r=r) if r > 0:\n            return r\n"
     "        case _:\n            return 0\n", "guards ('case ... if ...') are not supported", 11),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle(r=1):\n            return 1\n"
     "        case _:\n            return 0\n", "only capture names and '_' are supported inside a class pattern", 11),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case other:\n            return 1\n",
     "a capture pattern ('case other:') is not supported", 11),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle():\n            return 1\n"
     "        case Circle():\n            return 2\n        case _:\n            return 0\n",
     "case 'Circle' is already handled above", 13),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle(r=s):\n            return 1\n"
     "        case _:\n            return 0\n", "capturing into the match subject 's'", 11),
    ("def f(x: int) -> int:\n    match x:\n        case 1:\n            return 1\n    return 0\n",
     "'match' is supported on an enum, a Literal type or a union", 2),
    (COLOR + "def f(c: Color) -> int:\n    match c:\n        case Color.RED:\n            return 1\n"
     "        case Color.GREEN:\n            return 2\n", "may reach the end without returning", 6),
    (SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle(r=r):\n            pass\n"
     "        case _:\n            pass\n    return r\n", "'r' is used outside the block that first assigns it", 15),
    # Optional
    (OPT + "def f(x: Optional[int]) -> bool:\n    return x == None\n", "'== None' is not supported; write 'is None'", 3),
    ("def f(x: int) -> bool:\n    return x is None\n", "'x' is a 'int', which is never None", 2),
    ("def f(x: int) -> bool:\n    return x is 1\n", "'is' is only supported against None", 2),
    (OPT + "def f(x: Optional[int]) -> int:\n    if x:\n        return 1\n    return 0\n",
     "write 'x is not None'", 3),
    (OPT + "def f(x: Optional[int]) -> int:\n    return x + 1\n", "'+' needs 'int', got 'Optional[int]'", 3),
    (OPT + "def f(x: Optional[int]) -> bool:\n    return x < 1\n", "'<' on 'Optional[int]' is not supported", 3),
    (OPT + "def f(x: int) -> int:\n    y = None\n    return x\n", "cannot infer a type for 'y'", 3),
    (OPT + "def f(o: Optional[list[int]]) -> int:\n    if o is not None:\n        o.append(1)\n    return 0\n",
     "changing an optional list in place", 4),
    ("from typing import Literal\nM = Literal['a', 'b']\ndef f(ms: list[M]) -> bool:\n    return 'c' in ms\n",
     "'c' is not a value of 'M'", 4),
    # tuples
    ("def f(t: tuple[int, int], i: int) -> int:\n    return t[i]\n", "a tuple index must be an integer literal", 2),
    ("def f(t: tuple[int, int]) -> int:\n    return t[2]\n", "tuple index 2 is out of range", 2),
    ("def f(t: tuple[int, int], a: int) -> int:\n    a, b = t\n    return a\n",
     "tuple unpacking must bind new names; 'a' is already bound", 2),
    ("def f(a: int, b: int) -> int:\n    a, b = b, a\n    return a\n", "tuple unpacking must bind new names", 2),
    ("def f(t: tuple[int, int]) -> bool:\n    return t == (1, 2, 3)\n", "tuples of different lengths", 2),
    ("def f(t: tuple[int, int]) -> bool:\n    return t < t\n", "'<' on 'tuple[int, int]' is not supported", 2),
    ("def f(ps: list[tuple[int, int]]) -> bool:\n    #@ ensures all(p[0] > 0 for p in ps)\n    return True\n",
     "quantifying over tuples is not supported", 2),
    # lists
    ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    return ys.pop() + 1\n",
     "'pop()' is supported only as 'x = xs.pop()' or as a statement", 3),
    ("def f(xs: list[int]) -> list[int]:\n    ys = list(xs)\n    ys.pop(0)\n    return ys\n",
     "'pop(i)' is not supported yet", 3),
    ("def f(xs: list[int]) -> int:\n    x = xs.pop()\n    return x\n", "cannot modify parameter 'xs' in place", 2),
    ("def g(i: int) -> int:\n    return i\ndef f(xs: list[int], i: int) -> int:\n    return xs[g(i)]\n",
     "an index that may be negative is read twice", 4),
])
def test_rejects_m3(src: str, message: str, line: int) -> None:
    rejects(src, message, line)


# ── soundness: narrowing only where Python's flow guarantees it ──────

@pytest.mark.parametrize("src", [
    # reassigned in a nested block: after it, x may be None
    OPT + "def f(x: Optional[int], c: bool) -> int:\n    if x is not None:\n        if c:\n            x = None\n"
          "        return x + 1\n    return 0\n",
    # reassigned later in a loop body: a later iteration starts with the new value
    OPT + "def f(x: Optional[int], n: int) -> int:\n    if x is None:\n        return 0\n    s = 0\n"
          "    while n > 0:\n        s += x\n        x = None\n        n -= 1\n    return s\n",
    OPT + "def f(x: Optional[int], ys: list[int]) -> int:\n    if x is None:\n        return 0\n    s = 0\n"
          "    for y in ys:\n        s += x\n        x = y if y > 0 else None\n    return s\n",
    # `or`: the right side sees x present, the then-branch does not
    OPT + "def f(x: Optional[int]) -> int:\n    if x is None or x > 0:\n        return x\n    return 0\n",
])
def test_narrowing_is_dropped_where_python_could_see_none(src: str) -> None:
    with pytest.raises(UnsupportedError) as exc:
        extract(src)
    assert "got 'Optional[int]'" in str(exc.value) or "returns a value of type 'Optional[int]'" in str(exc.value)


def test_reassigned_match_subject_loses_its_arm() -> None:
    rejects(SHAPES + "def f(s: Shape) -> int:\n    match s:\n        case Circle():\n            s = Square(1)\n"
            "            return s.r\n        case _:\n            return 0\n", "narrow it with isinstance or match", 13)


def test_else_of_isinstance_narrows_only_to_a_single_remaining_arm() -> None:
    src = (SHAPES.replace("Shape = Circle | Square", "@dataclass(frozen=True)\nclass Dot:\n    pass\n"
                          "Shape = Circle | Square | Dot")
           + "def f(s: Shape) -> int:\n    if isinstance(s, Circle):\n        return 0\n    return s.s\n")
    rejects(src, "narrow it with isinstance or match", 15)


def test_a_narrowed_arm_has_only_its_own_fields() -> None:
    rejects(SHAPES + "def f(s: Shape) -> int:\n    if isinstance(s, Circle):\n        return s.s\n    return 0\n",
            "'Circle' has no field 's'", 11)


@pytest.mark.parametrize("src", [
    # the field holds the same list object as `xs`
    POINT.replace("    y: int\n", "    y: list[int]\n")
    + "def f() -> Point:\n    xs = [1]\n    p = Point(0, xs)\n    xs.append(2)\n    return p\n",
    "def f() -> tuple[list[int], int]:\n    xs = [1]\n    t = (xs, 1)\n    xs.append(2)\n    return t\n",
    OPT + "def f() -> Optional[list[int]]:\n    xs = [1]\n    o: Optional[list[int]] = xs\n    xs.append(2)\n    return o\n",
])
def test_lists_stored_in_records_tuples_and_optionals_are_shared(src: str) -> None:
    rejects(src, "so it cannot be shared")


def test_list_read_from_a_record_field_is_not_fresh() -> None:
    rejects(POINT.replace("    y: int\n", "    y: list[int]\n")
            + "def f(p: Point) -> list[int]:\n    ys = p.y\n    ys.append(1)\n    return ys\n",
            "must be bound to a fresh list", 7)


def test_match_falls_through_like_python_when_no_case_matches() -> None:
    # A `match` that covers every member is exhaustive; one that does not falls through.
    ok = (COLOR + "def f(c: Color) -> int:\n    match c:\n        case Color.RED:\n            return 1\n"
          "        case Color.GREEN | Color.BLUE:\n            return 2\n")
    assert fn(ok)["name"] == "f"
    ok_wild = ok.replace("        case Color.GREEN | Color.BLUE:\n", "        case _:\n")
    assert fn(ok_wild)["name"] == "f"


def test_a_name_captured_in_several_cases_is_bound_once() -> None:
    # Sibling cases each bind `h` once: an immutable let, so the function stays pure.
    src = (DC + "@dataclass(frozen=True)\nclass A:\n    h: int\n@dataclass(frozen=True)\nclass Bx:\n    h: int\n"
           "U = A | Bx\ndef f(u: U) -> int:\n    match u:\n        case A(h=h):\n            return h\n"
           "        case Bx(h=h):\n            return h + 1\n")
    sw = fn(src)["body"][0]
    assert [c["body"][0]["mutable"] for c in sw["cases"]] == [False, False]


def test_assert_narrows_the_rest_of_the_block() -> None:
    f = fn(OPT + "def f(x: Optional[int]) -> int:\n    assert x is not None\n    return x + 1\n")
    assert ret(f["body"][1]) == B("+", V("x"), N(1))
