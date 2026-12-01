"""Fixed-arity tuples are tuples (also when homogeneous): literals, literal
indexing (negative too), unpacking into new names, tuples in records, `==`."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Edge:
    ends: tuple[int, int]
    weight: int


def ordered(a: int, b: int) -> tuple[int, int]:
    #@ ensures result[0] <= result[1]
    if a <= b:
        return (a, b)
    return b, a


def swap(t: tuple[int, bool]) -> tuple[bool, int]:
    #@ ensures result[0] == t[1] and result[1] == t[0]
    n, flag = t
    return (flag, n)


def last(t: tuple[int, int, int]) -> int:
    #@ ensures result == t[2]
    return t[-1]


def is_loop(e: Edge) -> bool:
    #@ ensures result == (e.ends[0] == e.ends[1])
    a, b = e.ends
    return a == b


def edge(a: int, b: int) -> Edge:
    #@ ensures result.ends == (a, b)
    return Edge((a, b), 1)


def same(p: tuple[int, int], q: tuple[int, int]) -> bool:
    #@ ensures result == (p[0] == q[0] and p[1] == q[1])
    return p == q


def sum_pairs(ps: list[tuple[int, int]]) -> int:
    total = 0
    for p in ps:
        x, y = p
        total += x + y
    return total
