"""`xs.pop()` removes and returns the last element; Python raises IndexError on
an empty list, so the model requires a non-empty list (also for a bare
`xs.pop()` statement)."""


def last(xs: list[int]) -> int:
    #@ requires len(xs) > 0
    #@ ensures result == xs[len(xs) - 1]
    ys = list(xs)
    v = ys.pop()
    return v


def drop_two(xs: list[int]) -> list[int]:
    #@ requires len(xs) >= 2
    #@ ensures result == xs[:len(xs) - 2]
    ys = list(xs)
    ys.pop()
    ys.pop()
    return ys


def drain(n: int) -> int:
    #@ requires n >= 0
    #@ ensures result == n
    stack: list[int] = []
    for i in range(n):
        #@ invariant len(stack) == i
        stack.append(i)
    count = 0
    while len(stack) > 0:
        #@ invariant count + len(stack) == n
        #@ decreases len(stack)
        stack.pop()
        count += 1
    return count
