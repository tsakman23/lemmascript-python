"""Parameter kinds, the user types they name, and strict structural equality.

A kind is the Python annotation text of a parameter or return:

* ``"int"``, ``"bool"``;
* ``"list[K]"``, ``"tuple[K1, K2, ...]"``, ``"Optional[K]"`` (also ``K | None``);
* a user type name, described by the contract's ``decls``:

  - ``{"kind": "record", "style": "dataclass" | "namedtuple" | "typeddict",
    "fields": [[name, kind], ...]}``;
  - ``{"kind": "enum", "members": [...]}`` (``class Color(Enum)``);
  - ``{"kind": "literal", "values": [...]}`` (``Mode = Literal["a", "b"]``);
  - ``{"kind": "union", "variants": [...]}`` (a union of frozen dataclasses,
    each variant a record decl of its own).

A ``TypeEnv`` pairs the decls with the Python namespace (the module's globals)
that holds the real classes, so values can be built and recognised.
"""
from __future__ import annotations

import ast
import dataclasses
import enum
import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

#: Parsed kinds: ("int",) ("bool",) ("list", K) ("tuple", (K, ...)) ("opt", K) ("named", name)
K = tuple[Any, ...]

SCALAR_KINDS = frozenset({"int", "bool"})

_LIST = {"list", "List"}
_TUPLE = {"tuple", "Tuple"}
_OPT = {"Optional"}


def _is_none(e: ast.expr) -> bool:
    return (isinstance(e, ast.Constant) and e.value is None) or (isinstance(e, ast.Name) and e.id == "None")


def _head(e: ast.expr) -> str | None:
    if isinstance(e, ast.Name):
        return e.id
    if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) and e.value.id in ("typing", "t"):
        return e.attr
    return None


def _parse(e: ast.expr) -> K | None:
    if isinstance(e, ast.Name):
        if e.id in SCALAR_KINDS:
            return (e.id,)
        if e.id == "None":
            return None
        return ("named", e.id)
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.BitOr):
        # `T | None` / `None | T`; any other union is unsupported.
        sides = [e.left, e.right]
        rest = [s for s in sides if not _is_none(s)]
        if len(rest) == 1:
            inner = _parse(rest[0])
            return None if inner is None else ("opt", inner)
        return None
    if isinstance(e, ast.Subscript):
        head = _head(e.value)
        args = list(e.slice.elts) if isinstance(e.slice, ast.Tuple) else [e.slice]
        if head in _LIST and len(args) == 1:
            inner = _parse(args[0])
            return None if inner is None else ("list", inner)
        if head in _OPT and len(args) == 1:
            inner = _parse(args[0])
            return None if inner is None else ("opt", inner)
        if head == "Union" and len(args) == 2 and sum(map(_is_none, args)) == 1:
            inner = _parse(next(a for a in args if not _is_none(a)))
            return None if inner is None else ("opt", inner)
        if head in _TUPLE and args and not any(isinstance(a, ast.Constant) and a.value is Ellipsis for a in args):
            elems = [_parse(a) for a in args]
            if any(x is None for x in elems):
                return None
            return ("tuple", tuple(elems))
    return None


@functools.lru_cache(maxsize=None)
def parse(kind: str) -> K | None:
    """The parsed kind, or None when the text is not a kind the harness knows."""
    try:
        tree = ast.parse(kind.strip(), mode="eval")
    except SyntaxError:
        return None
    return _parse(tree.body)


def show(k: K) -> str:
    tag = k[0]
    if tag in SCALAR_KINDS:
        return str(tag)
    if tag == "list":
        return f"list[{show(k[1])}]"
    if tag == "opt":
        return f"Optional[{show(k[1])}]"
    if tag == "tuple":
        return f"tuple[{', '.join(show(x) for x in k[1])}]"
    return str(k[1])


def list_elem(kind: str) -> str | None:
    """``"list[int]"`` → ``"int"``; None when ``kind`` is not a list kind."""
    k = parse(kind)
    return show(k[1]) if k is not None and k[0] == "list" else None


@dataclass(frozen=True)
class TypeEnv:
    """The contract's type declarations and the namespace holding their classes."""
    decls: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    ns: Mapping[str, Any] = field(default_factory=dict)
    #: False when ``ns`` is not the module's namespace (classes are not checked).
    has_ns: bool = True

    def decl(self, name: str) -> Mapping[str, Any] | None:
        d = self.decls.get(name)
        return d if isinstance(d, Mapping) else None

    def py_class(self, name: str) -> Any:
        return self.ns.get(name)

    def union_of(self, name: str) -> str | None:
        """The union whose variant ``name`` is, if any."""
        return next((u for u, d in self.decls.items()
                     if isinstance(d, Mapping) and d.get("kind") == "union" and name in (d.get("variants") or [])),
                    None)

    def fields(self, name: str) -> list[tuple[str, str]]:
        d = self.decl(name)
        assert d is not None and d.get("kind") == "record", name
        return [(str(f), str(k)) for f, k in d.get("fields") or []]


EMPTY = TypeEnv()


def contract_decls(c: object) -> Mapping[str, Mapping[str, Any]]:
    """A contract's type declarations (none until the frontend reports them)."""
    decls = getattr(c, "decls", None)
    return decls if isinstance(decls, Mapping) else {}


def _env(env: TypeEnv | None) -> TypeEnv:
    return env if env is not None else EMPTY


def why_unsupported(kind: str, env: TypeEnv | None = None) -> str | None:
    """None when values of ``kind`` can be generated, compared and converted;
    else the reason."""
    k = parse(kind)
    if k is None:
        return f"unknown kind {kind!r}"
    return _why(k, _env(env), ())


def _why(k: K, env: TypeEnv, stack: tuple[str, ...]) -> str | None:
    tag = k[0]
    if tag in SCALAR_KINDS:
        return None
    if tag in ("list", "opt"):
        return _why(k[1], env, stack)
    if tag == "tuple":
        return next((r for r in (_why(x, env, stack) for x in k[1]) if r), None)
    name = str(k[1])
    if name in stack:
        return None  # recursive types: checked once
    d = env.decl(name)
    if d is None:
        return f"no declaration for type {name!r}"
    dk = d.get("kind")
    stack = (*stack, name)
    if dk == "record":
        style = d.get("style")
        if style not in ("dataclass", "namedtuple", "typeddict"):
            return f"record {name!r} has unknown style {style!r}"
        if style != "typeddict" and env.has_ns and not callable(env.py_class(name)):
            return f"no Python class {name!r} in the module"
        for f, fk in env.fields(name):
            sub = parse(fk)
            if sub is None:
                return f"field {name}.{f} has unknown kind {fk!r}"
            if (r := _why(sub, env, stack)) is not None:
                return r
        return None
    if dk == "enum":
        cls = env.py_class(name)
        members = list(d.get("members") or [])
        if not members:
            return f"enum {name!r} has no members"
        if not env.has_ns:
            return None
        if not (isinstance(cls, type) and issubclass(cls, enum.Enum)):
            return f"no Enum class {name!r} in the module"
        if any(m not in cls.__members__ for m in members):
            return f"enum {name!r} members {members} do not match the class"
        return None
    if dk == "literal":
        vals = list(d.get("values") or [])
        if not vals or not all(isinstance(v, (str, int)) for v in vals):
            return f"literal {name!r} has no usable values"
        return None
    if dk == "union":
        variants = list(d.get("variants") or [])
        if not variants:
            return f"union {name!r} has no variants"
        for v in variants:
            vd = env.decl(str(v))
            if vd is None or vd.get("kind") != "record":
                return f"union {name!r} variant {v!r} is not a record"
            if (r := _why(("named", str(v)), env, stack)) is not None:
                return r
        return None
    return f"type {name!r} has unknown declaration kind {dk!r}"


def supported(kind: str, env: TypeEnv | None = None) -> bool:
    return why_unsupported(kind, env) is None


def orderable(k: K, env: TypeEnv) -> bool:
    """Whether ``sorted`` works on a list of this kind."""
    tag = k[0]
    if tag in SCALAR_KINDS:
        return True
    if tag == "tuple":
        return all(orderable(x, env) for x in k[1])
    if tag == "named":
        d = env.decl(str(k[1]))
        if d is not None and d.get("kind") == "literal":
            return len({type(v) for v in d.get("values") or []}) == 1
    return False


# --- strict structural equality ---------------------------------------------


def same(kind: str, a: Any, b: Any, env: TypeEnv | None = None) -> bool:
    """Structural equality that also requires both sides to have the kind's
    type: a ``bool`` is never an ``int``, a tuple never a list, a ``Color.RED``
    only equals ``Color.RED``, a record only a record of the same class whose
    fields are equal field by field, ``None`` only ``None``."""
    k = parse(kind)
    if k is None:
        return type(a) is type(b) and bool(a == b)
    return _same(k, a, b, _env(env))


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _same(k: K, a: Any, b: Any, env: TypeEnv) -> bool:
    tag = k[0]
    if tag == "bool":
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if tag == "int":
        return _int(a) and _int(b) and a == b
    if tag == "list":
        return (type(a) is list and type(b) is list and len(a) == len(b)
                and all(_same(k[1], x, y, env) for x, y in zip(a, b)))
    if tag == "tuple":
        return (type(a) is tuple and type(b) is tuple and len(a) == len(b) == len(k[1])
                and all(_same(e, x, y, env) for e, x, y in zip(k[1], a, b)))
    if tag == "opt":
        if a is None or b is None:
            return a is None and b is None
        return _same(k[1], a, b, env)
    name = str(k[1])
    d = env.decl(name)
    if d is None:
        return type(a) is type(b) and bool(a == b)
    dk = d.get("kind")
    if dk == "record":
        return _same_record(name, d, a, b, env)
    if dk == "enum":
        cls = env.py_class(name)
        return isinstance(a, enum.Enum) and type(a) is type(b) and a is b and (cls is None or type(a) is cls)
    if dk == "literal":
        return type(a) is type(b) and a == b and a in list(d.get("values") or [])
    if dk == "union":
        for v in d.get("variants") or []:
            cls = env.py_class(str(v))
            if isinstance(cls, type) and type(a) is cls:
                return _same(("named", str(v)), a, b, env)
        return False
    return type(a) is type(b) and bool(a == b)


def _same_record(name: str, d: Mapping[str, Any], a: Any, b: Any, env: TypeEnv) -> bool:
    fields = env.fields(name)
    if d.get("style") == "typeddict":
        names = {f for f, _ in fields}
        return (type(a) is dict and type(b) is dict and set(a) == names and set(b) == names
                and all(_same(parse(fk) or ("?",), a[f], b[f], env) for f, fk in fields))
    cls = env.py_class(name)
    if type(a) is not type(b) or (isinstance(cls, type) and type(a) is not cls):
        return False
    return all(hasattr(a, f) and hasattr(b, f) and _same(parse(fk) or ("?",), getattr(a, f), getattr(b, f), env)
               for f, fk in fields)


# --- hashable stand-ins --------------------------------------------------------


def freeze(v: Any) -> Any:
    """A hashable stand-in for an input value, distinguishing ``True`` from
    ``1``, lists from tuples, and records of different classes."""
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, list):
        return ("list", tuple(freeze(x) for x in v))
    if isinstance(v, enum.Enum):
        return ("enum", type(v).__qualname__, v.name)
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return ("dataclass", type(v).__qualname__,
                tuple((f.name, freeze(getattr(v, f.name))) for f in dataclasses.fields(v)))
    if isinstance(v, tuple):
        if type(v) is tuple:
            return ("tuple", tuple(freeze(x) for x in v))
        return ("namedtuple", type(v).__qualname__, tuple(freeze(x) for x in v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted(((repr(key), freeze(x)) for key, x in v.items()), key=lambda p: p[0])))
    return v


# --- finite kinds ----------------------------------------------------------------


def finite_values(kind: str, env: TypeEnv | None, cap: int) -> list[Any] | None:
    """Every value of ``kind`` when there are at most ``cap`` of them (bools,
    enums, literals, and optionals / tuples / records / unions of those)."""
    k = parse(kind)
    return None if k is None else _finite(k, _env(env), cap, ())


def _product(parts: Sequence[list[Any]], cap: int) -> list[tuple[Any, ...]] | None:
    total = 1
    for p in parts:
        total *= len(p)
        if total > cap:
            return None
    out: list[tuple[Any, ...]] = [()]
    for p in parts:
        out = [(*t, x) for t in out for x in p]
    return out


def _finite(k: K, env: TypeEnv, cap: int, stack: tuple[str, ...]) -> list[Any] | None:
    tag = k[0]
    if tag == "bool":
        return [False, True]
    if tag in ("int", "list"):
        return None
    if tag == "opt":
        inner = _finite(k[1], env, cap - 1, stack)
        return None if inner is None else [None, *inner]
    if tag == "tuple":
        parts = [_finite(x, env, cap, stack) for x in k[1]]
        if any(p is None for p in parts):
            return None
        return _product([p for p in parts if p is not None], cap)
    name = str(k[1])
    d = env.decl(name)
    if d is None or name in stack:
        return None
    stack = (*stack, name)
    dk = d.get("kind")
    if dk == "enum":
        cls = env.py_class(name)
        return [cls[m] for m in d.get("members") or []]
    if dk == "literal":
        return list(d.get("values") or [])
    if dk == "record":
        fields = env.fields(name)
        parts = [_finite(parse(fk) or ("int",), env, cap, stack) for _, fk in fields]
        if any(p is None for p in parts):
            return None
        rows = _product([p for p in parts if p is not None], cap)
        if rows is None:
            return None
        return [build_record(name, d, dict(zip((f for f, _ in fields), row)), env) for row in rows]
    if dk == "union":
        out: list[Any] = []
        for v in d.get("variants") or []:
            vals = _finite(("named", str(v)), env, cap - len(out), stack)
            if vals is None:
                return None
            out += vals
        return out if len(out) <= cap else None
    return None


def build_record(name: str, d: Mapping[str, Any], fields: Mapping[str, Any], env: TypeEnv) -> Any:
    """The Python value of record ``name`` with these field values."""
    if d.get("style") == "typeddict":
        return dict(fields)
    return env.py_class(name)(**fields)


def record_get(d: Mapping[str, Any], v: Any, f: str) -> Any:
    return v[f] if d.get("style") == "typeddict" else getattr(v, f)


__all__ = ["K", "SCALAR_KINDS", "TypeEnv", "EMPTY", "parse", "show", "list_elem", "supported",
           "why_unsupported", "contract_decls", "orderable", "same", "freeze", "finite_values", "build_record", "record_get"]
