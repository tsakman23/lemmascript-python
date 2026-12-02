"""Carry values across the boundary to Dafny's Python runtime and back.

Kinds, strict equality and hashing live in ``kinds``; they are re-exported
here. ``dafny translate py`` represents LemmaScript's emitted types as:

* ``seq<T>`` — ``_dafny.Seq`` (``.Elements`` is a Python list);
* tuples ``(A, B)`` — plain Python tuples;
* a datatype ``D`` — a base class ``D`` with one subclass ``D_<Ctor>`` per
  constructor, a ``NamedTuple`` of the constructor's fields (positional, in
  declaration order). Identifiers are mangled as ``names.python_candidates``
  describes (``my_field`` → ``my__field``, ``next`` → ``next_``). So a
  record ``datatype Point = Point(x: int, y: int)`` is ``Point_Point(x, y)``,
  an enum ``datatype Color = RED | GREEN`` is ``Color_RED()``, a union
  ``datatype Shape = Circle(r: int) | Square(side: int)`` is
  ``Shape_Circle(r)`` / ``Shape_Square(side)``, and the preamble's
  ``Option<T> = None | Some(value: T)`` is ``Option_None()`` /
  ``Option_Some(value)``.

A ``Codec`` maps Python values of a kind to one translated module's values
and back, generically from the contract's declarations: the Python side of a
record is the module's own class (``Point(**fields)``; a plain ``dict`` for a
``TypedDict``), of an enum its member (``Color["RED"]``), of a ``Literal`` the
value itself, of an ``Optional`` ``None`` or the value. Dafny names come from
``lsc info``'s ``emittedNames`` when it lists them (``"type"`` → ``type_``).
"""
from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from lemmascript_python.difftest.kinds import (
    EMPTY, SCALAR_KINDS, K, TypeEnv, build_record, freeze, list_elem, parse, record_get, same, supported,
    why_unsupported,
)
from lemmascript_python.difftest.names import dafny_ident, python_candidates

__all__ = ["SCALAR_KINDS", "TypeEnv", "Codec", "CodecError", "list_elem", "supported", "why_unsupported", "same",
           "freeze", "to_dafny", "from_dafny", "adapt"]


class CodecError(LookupError):
    """A declared type has no matching translated datatype (a NOT CHECKED reason)."""


def _seq_class() -> Any:
    # The Dafny Python runtime (pip: dafnyruntimepython), which translated
    # programs import as `_dafny`.
    return importlib.import_module("_dafny").Seq


@dataclass(frozen=True)
class _Datatype:
    base: type
    ctors: Mapping[str, type]  # Python-mangled constructor name → class

    def ctor(self, dafny_name: str) -> type | None:
        for cand in python_candidates(dafny_name):
            if cand in self.ctors:
                return self.ctors[cand]
        return None


@dataclass(frozen=True)
class _Record:
    """One record constructor: Python field (name, kind) at Dafny position."""
    name: str
    ctor: type
    slots: tuple[tuple[str, K, int], ...]
    decl: Mapping[str, Any]


class Codec:
    """Python ↔ Dafny values for the kinds of one environment and one
    translated module (``module`` None: lists and tuples only)."""

    def __init__(self, env: TypeEnv | None = None, module: ModuleType | None = None,
                 names: Mapping[str, str] | None = None) -> None:
        self.env = env if env is not None else EMPTY
        self.module = module
        self.names = dict(names or {})
        self._types: dict[str, _Datatype] = {}
        self._records: dict[tuple[str, str | None], _Record] = {}
        self._enums: dict[str, tuple[dict[Any, type], dict[type, Any]]] = {}

    # --- lookup ------------------------------------------------------------------

    def _dafny(self, name: str) -> str:
        return self.names.get(name, name)

    def _datatype(self, dafny_name: str) -> _Datatype:
        if dafny_name in self._types:
            return self._types[dafny_name]
        if self.module is None:
            raise CodecError(f"no translated module to find datatype {dafny_name!r} in")
        base = next((obj for cand in python_candidates(dafny_name)
                     if isinstance(obj := getattr(self.module, cand, None), type)), None)
        if base is None:
            raise CodecError(f"no datatype {dafny_name!r} in the translated module {self.module.__name__}")
        prefix = base.__name__ + "_"
        subclasses: list[type] = base.__subclasses__()
        ctors = {sub.__name__[len(prefix):]: sub for sub in subclasses
                 if sub.__name__.startswith(prefix) and sub.__module__ == base.__module__}
        dt = _Datatype(base, ctors)
        self._types[dafny_name] = dt
        return dt

    def _option(self) -> tuple[type, type]:
        dt = self._datatype("Option")
        none, some = dt.ctor("None"), dt.ctor("Some")
        if none is None or some is None:
            raise CodecError("the translated Option datatype lacks None / Some")
        return none, some

    def _record(self, name: str, union: str | None = None) -> _Record:
        key = (name, union)
        if key in self._records:
            return self._records[key]
        d = self.env.decl(name)
        if d is None or d.get("kind") != "record":
            raise CodecError(f"no record declaration for {name!r}")
        if union is None:
            # A union's variant class is no standalone type: its values are the
            # union's constructor (lsc emits no datatype named after the arm).
            union = self.env.union_of(name)
        dt = self._datatype(self._dafny(union if union is not None else name))
        ctor = dt.ctor(self._dafny(name))
        if ctor is None and union is None and len(dt.ctors) == 1:
            ctor = next(iter(dt.ctors.values()))
        if ctor is None:
            where = f"union {union!r}" if union is not None else f"datatype {name!r}"
            raise CodecError(f"no constructor for {name!r} in {where} (have {sorted(dt.ctors)})")
        dafny_fields: tuple[str, ...] = tuple(getattr(ctor, "_fields", ()))
        fields = self.env.fields(name)
        idx: list[int | None] = []
        for f, _ in fields:
            hit = next((dafny_fields.index(c) for c in python_candidates(self._dafny(f)) if c in dafny_fields), None)
            idx.append(hit)
        if len(dafny_fields) != len(fields) or None in idx or len(set(idx)) != len(idx):
            raise CodecError(f"record {name!r} fields {[f for f, _ in fields]} do not match "
                             f"the Dafny constructor's {list(dafny_fields)}")
        rec = _Record(name, ctor, tuple((f, parse(fk) or ("?",), i)
                                        for (f, fk), i in zip(fields, idx) if i is not None), d)
        self._records[key] = rec
        return rec

    def _enum(self, name: str) -> tuple[dict[Any, type], dict[type, Any]]:
        """(Python value → Dafny constructor class, and back) for an enum or literal."""
        if name in self._enums:
            return self._enums[name]
        d = self.env.decl(name)
        assert d is not None
        dt = self._datatype(self._dafny(name))
        fwd: dict[Any, type] = {}
        if d.get("kind") == "enum":
            cls = self.env.py_class(name)
            pairs = [(cls[m], self._dafny(str(m))) for m in d.get("members") or []]
        else:
            pairs = [(v, self.names.get(v) or dafny_ident(str(v)) if isinstance(v, str) else str(v))
                     for v in d.get("values") or []]
        for py, dn in pairs:
            ctor = dt.ctor(dn)
            if ctor is None:
                raise CodecError(f"no constructor {dn!r} for {py!r} in datatype {name!r} (have {sorted(dt.ctors)})")
            fwd[py] = ctor
        back = {c: py for py, c in fwd.items()}
        if len(back) != len(fwd):
            raise CodecError(f"two values of {name!r} share one Dafny constructor")
        self._enums[name] = (fwd, back)
        return fwd, back

    def prepare(self, kind: str) -> None:
        """Resolve every datatype ``kind`` needs now; raises ``CodecError``."""
        k = parse(kind)
        if k is None:
            raise CodecError(f"unknown kind {kind!r}")
        self._prepare(k, set())

    def _prepare(self, k: K, seen: set[str]) -> None:
        tag = k[0]
        if tag in ("list", "opt"):
            if tag == "opt":
                self._option()
            self._prepare(k[1], seen)
        elif tag == "tuple":
            for x in k[1]:
                self._prepare(x, seen)
        elif tag == "named" and k[1] not in seen:
            name = str(k[1])
            seen.add(name)
            d = self.env.decl(name)
            if d is None:
                raise CodecError(f"no declaration for type {name!r}")
            if d.get("kind") == "record":
                for _, sub, _ in self._record(name).slots:
                    self._prepare(sub, seen)
            elif d.get("kind") in ("enum", "literal"):
                self._enum(name)
            elif d.get("kind") == "union":
                for v in d.get("variants") or []:
                    for _, sub, _ in self._record(str(v), name).slots:
                        self._prepare(sub, seen)

    # --- conversion ----------------------------------------------------------------

    def to_dafny(self, kind: str, v: Any) -> Any:
        k = parse(kind)
        if k is None:
            raise CodecError(f"unknown kind {kind!r}")
        return self._to(k, v)

    def from_dafny(self, kind: str, v: Any) -> Any:
        """The Python value of a model result; a value of the wrong shape is
        left as is, so that ``same`` rejects it."""
        k = parse(kind)
        return v if k is None else self._from(k, v)

    def _to(self, k: K, v: Any) -> Any:
        tag = k[0]
        if tag in SCALAR_KINDS:
            return v
        if tag == "list":
            return _seq_class()([self._to(k[1], x) for x in v])
        if tag == "tuple":
            return tuple(self._to(e, x) for e, x in zip(k[1], v))
        if tag == "opt":
            none, some = self._option()
            return none() if v is None else some(self._to(k[1], v))
        name = str(k[1])
        d = self.env.decl(name)
        if d is None:
            raise CodecError(f"no declaration for type {name!r}")
        dk = d.get("kind")
        if dk == "record":
            return self._to_record(self._record(name), v)
        if dk in ("enum", "literal"):
            return self._enum(name)[0][v]()
        if dk == "union":
            for var in d.get("variants") or []:
                cls = self.env.py_class(str(var))
                if isinstance(cls, type) and type(v) is cls:
                    return self._to_record(self._record(str(var), name), v)
            raise CodecError(f"{v!r} is no variant of {name!r}")
        raise CodecError(f"type {name!r} has unknown declaration kind {dk!r}")

    def _to_record(self, rec: _Record, v: Any) -> Any:
        args: list[Any] = [None] * len(rec.slots)
        for f, sub, i in rec.slots:
            args[i] = self._to(sub, record_get(rec.decl, v, f))
        return rec.ctor(*args)

    def _from(self, k: K, v: Any) -> Any:
        tag = k[0]
        if tag in SCALAR_KINDS:
            return v
        if tag == "list":
            return [self._from(k[1], x) for x in v.Elements] if hasattr(v, "Elements") else v
        if tag == "tuple":
            if type(v) is not tuple or len(v) != len(k[1]):
                return v
            return tuple(self._from(e, x) for e, x in zip(k[1], v))
        try:
            if tag == "opt":
                none, some = self._option()
                if isinstance(v, none):
                    return None
                return self._from(k[1], getattr(v, "value")) if isinstance(v, some) else v
            name = str(k[1])
            d = self.env.decl(name)
            if d is None:
                return v
            dk = d.get("kind")
            if dk == "record":
                return self._from_record(self._record(name), v)
            if dk in ("enum", "literal"):
                back = self._enum(name)[1]
                return back.get(type(v), v)
            if dk == "union":
                for var in d.get("variants") or []:
                    rec = self._record(str(var), name)
                    if isinstance(v, rec.ctor):
                        return self._from_record(rec, v)
            return v
        except CodecError:
            return v

    def _from_record(self, rec: _Record, v: Any) -> Any:
        if not isinstance(v, rec.ctor):
            return v
        row: Any = v  # a NamedTuple of the constructor's fields
        fields = {f: self._from(sub, row[i]) for f, sub, i in rec.slots}
        try:
            return build_record(rec.name, rec.decl, fields, self.env)
        except Exception:  # e.g. a __post_init__ check: leave it for `same` to reject
            return v


_PLAIN = Codec()


def to_dafny(kind: str, v: Any) -> Any:
    return _PLAIN.to_dafny(kind, v)


def from_dafny(kind: str, v: Any) -> Any:
    return _PLAIN.from_dafny(kind, v)


def _plain(kind: str) -> bool:
    k = parse(kind)
    return k is not None and k[0] in SCALAR_KINDS


def adapt(fn: Callable[..., Any], param_kinds: Sequence[str], returns: str,
          codec: Codec | None = None) -> Callable[..., Any]:
    """Wrap a translated Dafny function to take and return Python values."""
    kinds = list(param_kinds)
    if all(_plain(k) for k in [*kinds, returns]):
        return fn
    c = codec if codec is not None else _PLAIN

    def call(*xs: Any) -> Any:
        return c.from_dafny(returns, fn(*(c.to_dafny(k, x) for k, x in zip(kinds, xs))))

    call.__name__ = getattr(fn, "__name__", "model")
    return call

