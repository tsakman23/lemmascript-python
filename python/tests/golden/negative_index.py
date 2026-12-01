"""List indices follow Python: a negative index counts from the end. An index
that may be negative is read as `i if i >= 0 else len(xs) + i`, so `xs[i - 1]`
with `i == 0` is the last element; known non-negative indices stay as they are."""


def previous(xs: list[int], i: int) -> int:
    #@ requires 0 <= i < len(xs)
    #@ ensures i == 0 ==> result == xs[len(xs) - 1]
    #@ ensures i > 0 ==> result == xs[i - 1]
    return xs[i - 1]


def at(xs: list[int], i: int) -> int:
    #@ requires -len(xs) <= i < len(xs)
    #@ ensures i >= 0 ==> result == xs[i]
    #@ ensures i < 0 ==> result == xs[len(xs) + i]
    return xs[i]


def set_previous(xs: list[int], i: int, v: int) -> list[int]:
    #@ requires 0 <= i < len(xs)
    #@ ensures len(result) == len(xs)
    #@ ensures i == 0 ==> result[len(xs) - 1] == v
    ys = list(xs)
    ys[i - 1] = v
    return ys


def total(xs: list[int]) -> int:
    s = 0
    for i in range(len(xs)):
        s += xs[i]
    for j, x in enumerate(xs):
        s += xs[j] - x
    return s
