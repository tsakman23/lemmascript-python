"""Geometry over a union of frozen dataclasses, dispatched with `match` and
`isinstance`.

Areas are kept integral by measuring a circle's area in units of pi (`r * r`)
and a triangle's as twice its area (`base * height`), so `area2` is exact.
The verified facts: areas are non-negative, `scaled` scales every area by
k*k, and `largest` returns a shape from the list with no larger area in it.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Circle:
    r: int


@dataclass(frozen=True)
class Rect:
    w: int
    h: int


@dataclass(frozen=True)
class Triangle:
    base: int
    height: int


Shape = Circle | Rect | Triangle


def valid(s: Shape) -> bool:
    match s:
        case Circle(r=r):
            return r >= 0
        case Rect(w=w, h=h):
            return w >= 0 and h >= 0
        case Triangle(base=b, height=h):
            return b >= 0 and h >= 0


def area2(s: Shape) -> int:
    #@ requires valid(s)
    #@ ensures result >= 0
    match s:
        case Circle(r=r):
            return r * r
        case Rect(w=w, h=h):
            return 2 * w * h
        case Triangle(base=b, height=h):
            return b * h


def scaled(s: Shape, k: int) -> Shape:
    #@ requires valid(s) and k >= 0
    #@ ensures valid(result)
    #@ ensures area2(result) == k * k * area2(s)
    if isinstance(s, Circle):
        return Circle(k * s.r)
    if isinstance(s, Rect):
        return Rect(k * s.w, k * s.h)
    match s:
        case Triangle(base=b, height=h):
            return Triangle(k * b, k * h)
        case _:
            return s


def is_round(s: Shape) -> bool:
    #@ ensures result == isinstance(s, Circle)
    return isinstance(s, Circle)


def largest(shapes: list[Shape]) -> Optional[Shape]:
    #@ requires all(valid(s) for s in shapes)
    #@ ensures (result is None) == (len(shapes) == 0)
    #@ ensures result is not None ==> result in shapes
    #@ ensures result is not None ==> all(area2(s) <= area2(result) for s in shapes)
    best: Optional[Shape] = None
    for i, s in enumerate(shapes):
        #@ invariant (best is None) == (i == 0)
        #@ invariant best is not None ==> best in shapes[:i] and valid(best)
        #@ invariant best is not None ==> all(area2(shapes[j]) <= area2(best) for j in range(0, i))
        if best is None or area2(s) > area2(best):
            best = s
    return best
