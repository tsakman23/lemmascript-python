"""Executable contract readings used by the differential harness."""
from __future__ import annotations

from lemmascript_python.contracts import load_source


def test_implication_becomes_executable_python() -> None:
    c = load_source("def f(x: int) -> int:\n    #@ requires x > 0 ==> x < 9\n    #@ ensures result == x\n    return x\n")["f"]
    assert c.requires == ["not x > 0 or bool(x < 9)"]
    assert c.ensures == ["result == x"]
    assert c.params == [("x", "int")] and c.returns == "int"


def test_nat_parameter_is_an_implicit_precondition() -> None:
    # The Dafny parameter is a nat, so the proof says nothing about n < 0.
    c = load_source("def f(n: int, m: int) -> int:\n    #@ type n nat\n    #@ requires m > 0\n    return n\n")["f"]
    assert c.requires == ["n >= 0", "m > 0"]


M3 = '''from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple, Optional, TypedDict


@dataclass(frozen=True)
class Point:
    x: int
    y: int


class Span(NamedTuple):
    lo: int
    hi: int


class Cfg(TypedDict):
    size: int
    tags: list[int]


class Color(Enum):
    RED = 1
    BLUE = 2


Mode = Literal["a", "b"]


@dataclass(frozen=True)
class Circle:
    r: int
    color: Color


@dataclass(frozen=True)
class Square:
    side: int
    corner: Optional[Point]


Shape = Circle | Square


def f(p: Point, s: Span, c: Cfg, m: Mode, sh: Shape, t: tuple[int, bool], o: Optional[int]) -> list[Point]:
    return [p]


def g(k: Literal["x", "y"], ps: list[tuple[Point, int]]) -> Optional[Color]:
    return None


def h(n: int) -> int:
    return n
'''


def test_m3_kinds_use_python_annotation_syntax() -> None:
    c = load_source(M3)
    assert c["f"].params == [("p", "Point"), ("s", "Span"), ("c", "Cfg"), ("m", "Mode"), ("sh", "Shape"),
                             ("t", "tuple[int, bool]"), ("o", "Optional[int]")]
    assert c["f"].returns == "list[Point]"
    assert c["g"].params == [("k", "Literal_x_y"), ("ps", "list[tuple[Point, int]]")]
    assert c["g"].returns == "Optional[Color]"


def test_decls_describe_every_reachable_user_type() -> None:
    c = load_source(M3)
    assert c["f"].decls == {
        "Cfg": {"kind": "record", "style": "typeddict", "fields": [["size", "int"], ["tags", "list[int]"]]},
        "Circle": {"kind": "record", "style": "dataclass", "fields": [["r", "int"], ["color", "Color"]]},
        "Color": {"kind": "enum", "members": ["RED", "BLUE"]},
        "Mode": {"kind": "literal", "values": ["a", "b"]},
        "Point": {"kind": "record", "style": "dataclass", "fields": [["x", "int"], ["y", "int"]]},
        "Shape": {"kind": "union", "variants": ["Circle", "Square"]},
        "Span": {"kind": "record", "style": "namedtuple", "fields": [["lo", "int"], ["hi", "int"]]},
        "Square": {"kind": "record", "style": "dataclass", "fields": [["side", "int"], ["corner", "Optional[Point]"]]},
    }
    assert c["g"].decls == {
        "Color": {"kind": "enum", "members": ["RED", "BLUE"]},
        "Literal_x_y": {"kind": "literal", "values": ["x", "y"]},
        "Point": {"kind": "record", "style": "dataclass", "fields": [["x", "int"], ["y", "int"]]},
    }


def test_decls_default_to_empty() -> None:
    c = load_source(M3)
    assert c["h"].decls == {} and c["h"].params == [("n", "int")]
    from lemmascript_python.contracts import FnContract
    assert FnContract("f", [], "int", [], []).decls == {}
