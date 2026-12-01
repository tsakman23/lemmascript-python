"""Optional values: None, `is None` / `is not None`, narrowing in if/elif,
`and` chains, conditional expressions, early exits, loops and `==>`, truthiness
of an always-truthy optional, and optional record fields."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Item:
    key: int
    note: Optional[int]


def find(xs: list[int], v: int) -> Optional[int]:
    #@ ensures result is not None ==> 0 <= result < len(xs) and xs[result] == v
    #@ ensures result is None ==> all(x != v for x in xs)
    for i, x in enumerate(xs):
        #@ invariant all(xs[k] != v for k in range(0, i))
        if x == v:
            return i
    return None


def or_default(o: Optional[int], d: int) -> int:
    #@ ensures o is None ==> result == d
    if o is None:
        return d
    return o


def plus(a: int | None, b: Optional[int]) -> int:
    if a is not None and b is not None:
        return a + b
    elif a is not None:
        return a
    return 0


def note_or_key(it: Item) -> int:
    return it.note if it.note is not None else it.key


def positive(o: Optional[int]) -> Optional[int]:
    #@ ensures result is not None ==> result > 0
    if o is not None and o > 0:
        return o
    return None


def doubled(o: Optional[int]) -> int:
    #@ requires o is not None
    if o is None:
        raise ValueError("missing")
    return 2 * o


def latest(items: list[Item]) -> Optional[Item]:
    best: Optional[Item] = None
    for it in items:
        if best is None or it.key > best.key:
            best = it
    return best


def has_note(it: Optional[Item]) -> bool:
    #@ ensures result == (it is not None)
    if it:
        return True
    return False


def same(a: Optional[int], b: Optional[int]) -> bool:
    return a == b or a == 0
