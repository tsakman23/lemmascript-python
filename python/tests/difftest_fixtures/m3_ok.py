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


def warm(c: Color) -> bool:
    #@ requires c != Color.BLUE
    #@ ensures result == (c is Color.RED)
    return c == Color.RED


def name_len(c: Color) -> int:
    match c:
        case Color.RED:
            return 3
        case Color.GREEN:
            return 5
        case _:
            return 4


def size(s: Shape) -> int:
    #@ requires not isinstance(s, Square) or s.side >= 0
    #@ ensures isinstance(s, Circle) ==> result == s.r
    match s:
        case Circle(r=r):
            return r
        case Square(side=side):
            return side


def get_or(x: Optional[int], d: int) -> int:
    #@ requires x is None or x >= 0
    if x is None:
        return d
    return x


def norm1(p: Optional[Point]) -> int:
    #@ requires p is None or p.x >= 0
    if p is None:
        return 0
    return p.x + abs(p.y)


def power(m: Literal["on", "off"]) -> int:
    if m == "on":
        return 1
    return 0


def swap_pair(t: tuple[int, bool]) -> tuple[bool, int]:
    #@ ensures result[0] == t[1]
    return (t[1], t[0])
