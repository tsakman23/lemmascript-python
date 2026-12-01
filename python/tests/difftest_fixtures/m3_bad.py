"""The M3 kinds again; the hand-edited model `m3_bad.dfy` gets each function
wrong in one way the conversion must not hide (see the comment above each
edited Dafny function)."""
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
    return Point(p.y, p.x)


def flip(p: Pair) -> Pair:
    return Pair(-p.a, not p.flag)


def next_color(c: Color) -> Color:
    if c is Color.RED:
        return Color.GREEN
    if c is Color.GREEN:
        return Color.BLUE
    return Color.RED


def toggle(m: Mode) -> Mode:
    if m == "fast":
        return "slow"
    return "fast"


def grow(s: Shape) -> Shape:
    if isinstance(s, Circle):
        return Circle(s.r + 1)
    return Square(s.side + 1)


def find(xs: list[int], v: int) -> Optional[int]:
    for i in range(len(xs)):
        if xs[i] == v:
            return i
    return None


def or_zero(x: Optional[int]) -> int:
    if x is None:
        return 0
    return x


def minmax(a: int, b: int) -> tuple[int, int]:
    if a <= b:
        return (a, b)
    return (b, a)


def relabel(b: Box, c: Color) -> Box:
    return {"items": b["items"], "label": c}


def last_stop(p: Path) -> Point:
    if p.end is not None:
        return p.end
    if len(p.hops) > 0:
        return p.hops[len(p.hops) - 1]
    return p.start
