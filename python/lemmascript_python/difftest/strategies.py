"""Input generation from parameter kinds.

Ints mix a fixed set of edge values (sign changes, word-size boundaries, and
values past 64 bits, where a fixed-width reading of Python's unbounded ints
would diverge) with Hypothesis' own integer strategy. Bools are just booleans.
Lists (``list[<kind>]``, nested freely) hold at most eight elements of their
element kind, and are often sorted when the elements are orderable, since
many contracts require sortedness; int lists are also drawn from small
naturals (zeros, duplicates, no negatives).

User types (see ``kinds``) are built as the real Python values the module
uses: a record is its class called with generated fields (a ``dict`` for a
``TypedDict``), an enum a member, a ``Literal`` one of its values, a union
one of its variants. ``Optional[T]`` is ``None`` half the time (Hypothesis
shrinks toward it) and a ``T`` otherwise; tuples are drawn element-wise.

When a function takes both an int and a list, its int arguments are often
replaced by the index-like values ``-len-1, -len, -1, 0, len-1, len`` of the
first list argument: the boundaries where indexing and slicing go wrong.
"""
from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import Any

from hypothesis import strategies as st

from lemmascript_python.difftest.kinds import (
    EMPTY, SCALAR_KINDS, K, TypeEnv, build_record, finite_values, freeze, list_elem, orderable, parse, supported,
)

__all__ = ["SUPPORTED_KINDS", "supported", "for_kind", "for_params", "pinned", "finite_space",
           "index_values", "pin_values"]

#: The scalar kinds; list, tuple, optional and declared kinds over them are
#: supported too (see `supported`).
SUPPORTED_KINDS = SCALAR_KINDS

_POSITIVE_EDGES = (1, 2, 3, 7, 10, 2**31, 2**63, 2**64 + 1)
EDGES: tuple[int, ...] = (0, *_POSITIVE_EDGES, *(-e for e in _POSITIVE_EDGES), 10**30)

#: Largest finite input space (bools, enums, literals, ...) enumerated
#: exhaustively instead of sampled.
EXHAUSTIVE_LIMIT = 4096
MAX_LIST = 8
#: Nesting of declared types below which a recursive type's optional or list
#: fields are cut to None / [] (so generation terminates).
MAX_DEPTH = 4


def _env(env: TypeEnv | None) -> TypeEnv:
    return env if env is not None else EMPTY


def _parsed(kind: str) -> K:
    k = parse(kind)
    if k is None:
        raise ValueError(f"no input strategy for parameter kind {kind!r}")
    return k


def for_kind(kind: str, env: TypeEnv | None = None) -> st.SearchStrategy[Any]:
    return _strategy(_parsed(kind), _env(env), 0)


def _strategy(k: K, env: TypeEnv, depth: int) -> st.SearchStrategy[Any]:
    tag = k[0]
    if tag == "int":
        # integers() first: Hypothesis shrinks toward the first branch, and only
        # that branch can shrink to the least failing value (101, not 2**31).
        # The small-range branch keeps narrow preconditions (0 <= n <= 100)
        # from rejecting nearly every input.
        return st.one_of(st.integers(), st.integers(-128, 128), st.sampled_from(EDGES))
    if tag == "bool":
        return st.booleans()
    if tag == "list":
        if depth > MAX_DEPTH:
            return st.just([])
        elem = k[1]
        lists = st.lists(_strategy(elem, env, depth), max_size=MAX_LIST)
        if elem[0] == "int":
            # Small naturals: zeros, duplicates, and all-non-negative lists, which
            # contracts often require and wide ints almost never produce.
            small = st.lists(st.integers(0, 3), max_size=MAX_LIST)
            return st.one_of(lists, lists.map(sorted), small)
        if orderable(elem, env):
            return st.one_of(lists, lists.map(sorted))
        return lists
    if tag == "tuple":
        return st.tuples(*(_strategy(e, env, depth) for e in k[1]))
    if tag == "opt":
        if depth > MAX_DEPTH:
            return st.none()
        return st.one_of(st.none(), _strategy(k[1], env, depth))
    return _named(str(k[1]), env, depth + 1)


def _named(name: str, env: TypeEnv, depth: int) -> st.SearchStrategy[Any]:
    d = env.decl(name)
    if d is None:
        raise ValueError(f"no declaration for type {name!r}")
    dk = d.get("kind")
    if dk == "record":
        fields = env.fields(name)
        parts = {f: _strategy(_parsed(fk), env, depth) for f, fk in fields}
        return st.fixed_dictionaries(parts).map(lambda kw: build_record(name, d, kw, env))
    if dk == "enum":
        cls = env.py_class(name)
        return st.sampled_from([cls[m] for m in d.get("members") or []])
    if dk == "literal":
        return st.sampled_from(list(d.get("values") or []))
    if dk == "union":
        return st.one_of(*(_named(str(v), env, depth) for v in d.get("variants") or []))
    raise ValueError(f"no input strategy for type {name!r} ({dk!r})")


def index_values(n: int) -> list[int]:
    """Index-like ints for a list of length ``n``, deduplicated, in order."""
    return list(dict.fromkeys((-n - 1, -n, -1, 0, n - 1, n)))


def _index_like(kinds: Sequence[str]) -> tuple[int, list[int]] | None:
    """(first list position, int positions) when indices make sense."""
    lists = [i for i, k in enumerate(kinds) if list_elem(k) is not None]
    ints = [i for i, k in enumerate(kinds) if k == "int"]
    return (lists[0], ints) if lists and ints else None


def for_params(kinds: Sequence[str], env: TypeEnv | None = None) -> st.SearchStrategy[tuple[Any, ...]]:
    base = st.tuples(*(for_kind(k, env) for k in kinds))
    shape = _index_like(kinds)
    if shape is None:
        return base
    li, ints = shape

    @st.composite
    def indexed(draw: st.DrawFn) -> tuple[Any, ...]:
        xs = list(draw(base))
        idx = index_values(len(xs[li]))
        for i in ints:
            # 0 (what Hypothesis shrinks to) keeps the plain draw.
            if draw(st.integers(0, 3)):
                xs[i] = draw(st.sampled_from(idx))
        return tuple(xs)

    return indexed()


def pin_values(kind: str, env: TypeEnv | None = None) -> list[Any]:
    """Edge values of one kind, the most basic first (deduplicated)."""
    return _pins(_parsed(kind), _env(env), 0)


def _dedup(vals: list[Any]) -> list[Any]:
    out: list[Any] = []
    for v in vals:
        if not any(type(v) is type(o) and v == o for o in out):
            out.append(v)
    return out


def _rows(parts: Sequence[list[Any]]) -> list[tuple[Any, ...]]:
    """Row ``i`` takes each part's ``i``-th value (cycling): every value of
    every part appears, the most basic ones together in row 0."""
    n = max((len(p) for p in parts), default=1)
    return [tuple(p[i % len(p)] for p in parts) for i in range(n)]


def _pins(k: K, env: TypeEnv, depth: int) -> list[Any]:
    tag = k[0]
    if tag == "int":
        return [0, -1, 1, -7, 3, 2**63, -(2**64 + 1)]
    if tag == "bool":
        return [False, True]
    if tag == "list":
        if depth > MAX_DEPTH:
            return [[]]
        elem = k[1]
        e = _pins(elem, env, depth)  # never empty
        first5 = e[:5]
        cands: list[list[Any]] = [
            [], [e[0]], [e[1 % len(e)]], [e[2 % len(e)]] * 2,  # singletons, a duplicate
            sorted(first5) if orderable(elem, env) else first5,
            sorted(first5, reverse=True) if orderable(elem, env) else first5[::-1],
            [e[-1]],
        ]
        if elem[0] == "int":
            cands += [[0, 2**63], [2**63]]
        return _dedup(cands)
    if tag == "tuple":
        return _dedup(_rows([_pins(x, env, depth) for x in k[1]]))
    if tag == "opt":
        return [None] if depth > MAX_DEPTH else [None, *_pins(k[1], env, depth)]
    return _named_pins(str(k[1]), env, depth + 1)


def _named_pins(name: str, env: TypeEnv, depth: int) -> list[Any]:
    d = env.decl(name)
    if d is None:
        raise ValueError(f"no edge values for type {name!r}")
    dk = d.get("kind")
    if dk == "record":
        fields = env.fields(name)
        rows = _rows([_pins(_parsed(fk), env, depth) for _, fk in fields])
        return [build_record(name, d, dict(zip((f for f, _ in fields), row)), env) for row in rows]
    if dk == "enum":
        cls = env.py_class(name)
        members = list(d.get("members") or [])
        return _dedup([cls[members[0]], cls[members[-1]]])
    if dk == "literal":
        vals = list(d.get("values") or [])
        return _dedup([vals[0], vals[-1]])
    if dk == "union":
        per = [_named_pins(str(v), env, depth) for v in d.get("variants") or []]
        # Interleaved: each variant's most basic value first.
        return [v for row in itertools.zip_longest(*per, fillvalue=_MISSING) for v in row if v is not _MISSING]
    raise ValueError(f"no edge values for type {name!r} ({dk!r})")


_MISSING = object()


def _pin(kind: str, value: int) -> Any:
    return value if kind == "int" else value < 0


def pinned(kinds: Sequence[str], env: TypeEnv | None = None) -> list[tuple[Any, ...]]:
    """Explicit edge tuples tried after the search (deduplicated)."""
    n = len(kinds)
    rows: list[list[int]] = [
        [0] * n,
        [-1] * n,
        [1] * n,
        [1 if i % 2 == 0 else -1 for i in range(n)],
        [-1 if i % 2 == 0 else 1 for i in range(n)],
        [-7 if i % 2 == 0 else 3 for i in range(n)],
        [2**63 if i % 2 == 0 else -(2**64 + 1) for i in range(n)],
    ]
    pins = {k: pin_values(k, env) for k in kinds if k not in SCALAR_KINDS}
    longest = max((len(p) for p in pins.values()), default=0)
    out: list[tuple[Any, ...]] = []
    seen: set[Any] = set()

    def add(t: tuple[Any, ...]) -> None:
        key = freeze(t)
        if key not in seen:
            seen.add(key)
            out.append(t)

    for r in range(max(len(rows), longest)):
        row = rows[r % len(rows)]
        add(tuple(pins[k][r % len(pins[k])] if k in pins else _pin(k, row[i])
                  for i, k in enumerate(kinds)))
    shape = _index_like(kinds)
    if shape is not None:
        li, ints = shape
        for lst in pins[kinds[li]]:
            for v in index_values(len(lst)):
                add(tuple(lst if i == li else v if i in ints else
                          pins[k][0] if k in pins else _pin(k, 0)
                          for i, k in enumerate(kinds)))
    return out


def finite_space(kinds: Sequence[str], env: TypeEnv | None = None) -> Iterator[tuple[object, ...]] | None:
    """Every input, when the space is small enough to enumerate (bools, enums,
    literals, and optionals, tuples, records and unions of them)."""
    spaces: list[list[Any]] = []
    total = 1
    for k in kinds:
        vals = finite_values(k, env, EXHAUSTIVE_LIMIT)
        if vals is None:
            return None
        total *= len(vals)
        if total > EXHAUSTIVE_LIMIT:
            return None
        spaces.append(vals)
    return itertools.product(*spaces)
