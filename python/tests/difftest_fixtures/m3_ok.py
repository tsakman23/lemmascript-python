"""M3 data types with a faithful (generated) model: records of every style,
an enum, a Literal alias, a union of frozen dataclasses, Optional, tuples,
and their nestings."""
from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple, Optional, TypedDict


@dataclass(frozen=True)
class Point:
    x: int
    y: int


class Pair(NamedTuple):
    a: int
    flag: bool


class Color(Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class Box(TypedDict):
    items: list[int]
    label: Color


Mode = Literal["fast", "slow"]


@dataclass(frozen=True)
class Circle:
    r: int


@dataclass(frozen=True)
class Square:
    side: int


Shape = Circle | Square


@dataclass(frozen=True)
class Path:
    start: Point
    hops: list[Point]
    end: Optional[Point]


def swap(p: Point) -> Point:
    #@ ensures result.x == p.y and result.y == p.x
    return Point(p.y, p.x)


def flip(p: Pair) -> Pair:
    #@ ensures result.flag != p.flag
    return Pair(-p.a, not p.flag)


def next_color(c: Color) -> Color:
    #@ ensures result != c
    if c is Color.RED:
        return Color.GREEN
    if c is Color.GREEN:
        return Color.BLUE
    return Color.RED


def toggle(m: Mode) -> Mode:
    #@ ensures result != m
    if m == "fast":
        return "slow"
    return "fast"


def area(s: Shape) -> int:
    #@ ensures result >= 0
    if isinstance(s, Circle):
        return 3 * s.r * s.r
    return s.side * s.side


def grow(s: Shape) -> Shape:
    if isinstance(s, Circle):
        return Circle(s.r + 1)
    return Square(s.side + 1)


def find(xs: list[int], v: int) -> Optional[int]:
    #@ ensures (result is None) == (v not in xs)
    for i in range(len(xs)):
        if xs[i] == v:
            return i
    return None


def or_zero(x: Optional[int]) -> int:
    if x is None:
        return 0
    return x


def minmax(a: int, b: int) -> tuple[int, int]:
    #@ ensures result[0] <= result[1]
    if a <= b:
        return (a, b)
    return (b, a)


def relabel(b: Box, c: Color) -> Box:
    #@ requires len(b["items"]) > 0
    #@ ensures result["label"] == c
    return {"items": b["items"], "label": c}


def hop_count(p: Path) -> int:
    #@ ensures result >= len(p.hops)
    if p.end is None:
        return len(p.hops)
    return len(p.hops) + 1


def last_stop(p: Path) -> Point:
    if p.end is not None:
        return p.end
    if len(p.hops) > 0:
        return p.hops[len(p.hops) - 1]
    return p.start


def xs_of(ps: list[Point]) -> list[int]:
    #@ ensures len(result) == len(ps)
    return [p.x for p in ps]
