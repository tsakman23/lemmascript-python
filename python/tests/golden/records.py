"""Records: frozen dataclasses, NamedTuples and TypedDicts become record datatypes.
Positional and keyword construction, field access, dataclasses.replace,
structural equality, TypedDict dict literals and key reads, nested records."""
from dataclasses import dataclass, replace
from typing import NamedTuple, TypedDict


@dataclass(frozen=True)
class Point:
    x: int
    y: int


class Span(NamedTuple):
    lo: int
    hi: int


class Config(TypedDict):
    size: int
    strict: bool


@dataclass(frozen=True)
class Segment:
    start: Point
    end: Point
    tags: list[int]


def origin() -> Point:
    #@ ensures result.x == 0 and result.y == 0
    return Point(0, y=0)


def shifted(p: Point, dx: int) -> Point:
    #@ ensures result.x == p.x + dx and result.y == p.y
    return replace(p, x=p.x + dx)


def width(s: Span) -> int:
    #@ requires s.lo <= s.hi
    #@ ensures result >= 0
    return s.hi - s.lo


def same(p: Point, q: Point) -> bool:
    #@ ensures result == (p.x == q.x and p.y == q.y)
    return p == q


def config(n: int) -> Config:
    #@ ensures result["size"] == n and result["strict"]
    c: Config = {"size": n, "strict": True}
    return c


def loosened(c: Config) -> Config:
    #@ ensures result["size"] == c["size"] and not result["strict"]
    return Config(size=c["size"], strict=False)


def length2(s: Segment) -> int:
    #@ ensures result >= 0
    dx = s.end.x - s.start.x
    dy = s.end.y - s.start.y
    return dx * dx + dy * dy


def tagged(p: Point, q: Point, t: int) -> Segment:
    #@ ensures result.start == p and len(result.tags) == 1
    tags = [t]
    return Segment(start=p, end=q, tags=tags)
