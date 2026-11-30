"""Calls inside `and` / `or` / conditional expressions run only when Python evaluates them."""


def count_up(x: int) -> int:
    #@ requires x > 0
    #@ ensures result == x
    s = 0
    i = 0
    while i < x:
        #@ invariant 0 <= i <= x
        #@ invariant s == i
        #@ decreases x - i
        s += 1
        i += 1
    return s


def both_positive(x: int) -> bool:
    #@ ensures result == (x > 0)
    return x > 0 and count_up(x) > 0


def either(x: int) -> bool:
    #@ ensures result
    return x <= 0 or count_up(x) > 0


def pick(x: int) -> int:
    #@ ensures result >= 0
    return count_up(x) if x > 0 else 0
