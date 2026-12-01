"""A union of frozen dataclasses is a sum datatype dispatched by class:
construction, isinstance (with narrowing, early exit and else-branch
narrowing), and `match` with class patterns, captures, `|` and `case _`."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Circle:
    r: int


@dataclass(frozen=True)
class Rect:
    w: int
    h: int


@dataclass(frozen=True)
class Empty:
    pass


Shape = Circle | Rect | Empty


def area(s: Shape) -> int:
    #@ ensures result >= 0
    match s:
        case Circle(r=r):
            return 3 * r * r
        case Rect(w, h):
            return abs(w * h)
        case Empty():
            return 0


def is_round(s: Shape) -> bool:
    #@ ensures result == isinstance(s, Circle)
    return isinstance(s, Circle)


def radius(s: Shape) -> int:
    #@ ensures isinstance(s, Circle) ==> result == s.r
    if isinstance(s, Circle):
        return s.r
    return 0


def width(s: Shape) -> int:
    if not isinstance(s, Rect):
        return 0
    return s.w


def unit() -> Shape:
    #@ ensures isinstance(result, Circle) and result.r == 1
    return Circle(1)


def grown(s: Shape) -> Shape:
    match s:
        case Circle(r=r):
            return Circle(r + 1)
        case Rect(w=w, h=_):
            return Rect(w + 1, s.h)
        case _:
            return s


def round_count(ss: list[Shape]) -> int:
    #@ ensures 0 <= result <= len(ss)
    n = 0
    for i, s in enumerate(ss):
        #@ invariant 0 <= n <= i
        match s:
            case Circle() | Empty():
                n += 1
            case _:
                pass
    return n


def two(s: Shape) -> int:
    if isinstance(s, Circle) and s.r > 0:
        return s.r
    elif isinstance(s, Rect):
        return s.w + s.h
    else:
        return 0
