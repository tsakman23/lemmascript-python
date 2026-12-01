"""Searches that may come back empty, returning `Optional[int]`.

`find_index` returns the first position of a value or None; `find_last`
the last one. Callers narrow the result with `is None` / `is not None`: the
verifier only lets them use the index once it is known to be present, and the
contracts pin down both outcomes exactly.
"""
from typing import Optional


def find_index(xs: list[int], v: int) -> Optional[int]:
    #@ ensures result is not None ==> 0 <= result < len(xs) and xs[result] == v
    #@ ensures result is not None ==> all(xs[k] != v for k in range(0, result))
    #@ ensures result is None ==> all(xs[k] != v for k in range(0, len(xs)))
    for i, x in enumerate(xs):
        #@ invariant all(xs[k] != v for k in range(0, i))
        if x == v:
            return i
    return None


def find_last(xs: list[int], v: int) -> Optional[int]:
    #@ ensures result is not None ==> 0 <= result < len(xs) and xs[result] == v
    #@ ensures result is not None ==> all(xs[k] != v for k in range(result + 1, len(xs)))
    #@ ensures result is None ==> all(xs[k] != v for k in range(0, len(xs)))
    i = len(xs) - 1
    while i >= 0:
        #@ invariant -1 <= i < len(xs)
        #@ invariant all(xs[k] != v for k in range(i + 1, len(xs)))
        #@ decreases i + 1
        if xs[i] == v:
            return i
        i -= 1
    return None


def contains(xs: list[int], v: int) -> bool:
    #@ ensures result == (v in xs)
    return find_index(xs, v) is not None


def index_or(xs: list[int], v: int, default: int) -> int:
    #@ ensures result == default or (0 <= result < len(xs) and xs[result] == v)
    r = find_index(xs, v)
    if r is None:
        return default
    return r
