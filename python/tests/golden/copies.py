"""Copies are fresh clones, and comprehension binders never shadow another binding."""


def copy_then_grow(xs: list[int]) -> int:
    #@ ensures result == 2 * len(xs) + 1
    ys = list(xs)
    ys.append(1)
    return len(xs) + len(ys)


def identity_comprehension_copy(xs: list[int]) -> list[int]:
    #@ ensures len(result) == len(xs) + 1
    ys = [x for x in xs]
    ys.append(0)
    return ys


def double(xs: list[int]) -> list[int]:
    #@ ensures len(result) == len(xs)
    return [x * 2 for x in xs]


def binder_named_like_a_function(xs: list[int]) -> list[int]:
    #@ requires all(double >= 0 for double in xs)
    #@ ensures len(result) == len(xs)
    return [double + 1 for double in double(xs)]


def any_doubled_above(xs: list[int], k: int) -> bool:
    #@ ensures result == any(double > k for double in double(xs))
    return any(double > k for double in double(xs))


def binder_named_like_a_later_local(xs: list[int]) -> int:
    #@ ensures result == len(xs) + 5
    ys = [x + 1 for x in xs]
    x = 5
    return x + len(ys)


def sibling_comprehensions(xs: list[int]) -> int:
    #@ ensures result <= len(xs)
    ys = [x + 1 for x in xs]
    zs = [x for x in ys if x > 0]
    return len(zs) if all(x > 0 for x in zs) else 0
