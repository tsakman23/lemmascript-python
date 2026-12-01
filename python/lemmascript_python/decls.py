"""Module-level user type declarations (M3): records, enums, ``Literal`` aliases
and unions of frozen dataclasses, collected into a ``TypeTable`` and emitted
as Raw IR ``typeDecls``.

Accepted forms (anything else in a class body or alias is rejected):

* ``@dataclass(frozen=True)`` classes with annotated fields, no defaults, no
  methods, no bases; ``class P(NamedTuple)`` and ``class P(TypedDict)``
  (total) likewise. They become ``record`` typeDecls.
* ``class Color(Enum)`` whose members are distinct ``int``/``str`` literals,
  or all ``auto()``. Members are identified by name, so the typeDecl is the
  ``string-union`` of member names.
* ``Mode = Literal["a", "b"]`` (also ``Mode: TypeAlias = ...`` and PEP 695
  ``type Mode = ...``): a ``string-union`` of the values.
* ``Shape = Circle | Square`` (or ``Union[...]``) over frozen dataclasses: a
  ``discriminated-union`` whose variants are the classes. Python dispatches on
  the class, so the discriminant is synthetic (``TypeTable.DISCRIMINANT``).
  A class is an arm of at most one union, and an arm is never a standalone
  type: its constructor is the union's (Dafny would otherwise see two
  constructors named ``Circle``).
"""
from __future__ import annotations

import ast
import builtins
from typing import Any

from lemmascript_python.errors import UnsupportedError
from lemmascript_python.pytypes import TypeTable, UserType, _union_arms, from_annotation, literal_values


def _err(msg: str, node: ast.AST) -> UnsupportedError:
    return UnsupportedError(msg, getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def _is_docstring(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base is not None else None
    return None


def alias_parts(s: ast.stmt) -> tuple[str, ast.expr] | None:
    """``X = T`` / ``X: TypeAlias = T`` / ``type X = T`` at module level → (X, T)."""
    if isinstance(s, ast.TypeAlias):
        if s.type_params:
            raise _err("generic type aliases are not supported", s)
        assert isinstance(s.name, ast.Name)
        return s.name.id, s.value
    if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
        return s.targets[0].id, s.value
    if (isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.value is not None
            and _dotted(s.annotation) in ("TypeAlias", "typing.TypeAlias")):
        return s.target.id, s.value
    return None


def is_type_alias(s: ast.stmt) -> bool:
    if isinstance(s, ast.TypeAlias):
        return True
    parts = alias_parts(s)
    if parts is None:
        return False
    v = parts[1]
    return (_union_arms(v) is not None
            or (isinstance(v, ast.Subscript) and isinstance(v.value, ast.Name) and v.value.id == "Literal")
            or isinstance(s, ast.AnnAssign))


def _record_style(c: ast.ClassDef) -> str:
    bases = [_dotted(b) for b in c.bases]
    if bases in (["NamedTuple"], ["typing.NamedTuple"]):
        return "namedtuple"
    if bases in (["TypedDict"], ["typing.TypedDict"]):
        return "typeddict"
    if bases in (["Enum"], ["enum.Enum"]):
        return "enum"
    if not c.bases:
        return "dataclass"
    names = ", ".join(ast.unparse(b) for b in c.bases)
    if any(b in ("IntEnum", "StrEnum", "Flag", "IntFlag", "enum.IntEnum", "enum.StrEnum", "enum.Flag",
                 "enum.IntFlag") for b in bases):
        raise _err(f"'{c.name}({names})': only plain 'Enum' is supported (IntEnum and StrEnum members compare "
                   "equal to plain ints and strings)", c)
    raise _err(f"class '{c.name}' may not inherit from '{names}' (supported: frozen dataclasses, NamedTuple, "
               "TypedDict, Enum)", c)


def _check_dataclass_decorator(c: ast.ClassDef) -> None:
    if not c.decorator_list:
        raise _err(f"class '{c.name}' must be a '@dataclass(frozen=True)', NamedTuple, TypedDict or Enum "
                   "(classes with methods are not supported)", c)
    if len(c.decorator_list) != 1:
        raise _err(f"class '{c.name}' may only have the '@dataclass(frozen=True)' decorator", c.decorator_list[1])
    d = c.decorator_list[0]
    head = _dotted(d.func) if isinstance(d, ast.Call) else _dotted(d)
    if head not in ("dataclass", "dataclasses.dataclass"):
        raise _err(f"decorator '{ast.unparse(d)}' is not supported on a class", d)
    frozen = (isinstance(d, ast.Call) and not d.args and len(d.keywords) == 1 and d.keywords[0].arg == "frozen"
              and isinstance(d.keywords[0].value, ast.Constant) and d.keywords[0].value.value is True)
    if not frozen:
        if isinstance(d, ast.Call) and any(k.arg == "frozen" for k in d.keywords) and len(d.keywords) > 1:
            raise _err(f"'{ast.unparse(d)}': only 'frozen=True' is supported (other dataclass options change "
                       "equality, ordering or construction)", d)
        raise _err("mutable records are not supported: only frozen dataclasses ('@dataclass(frozen=True)')", d)


def _field_name(name: str, node: ast.AST, cls: str) -> None:
    if name.startswith("_"):
        raise _err(f"field '{name}' of '{cls}': names starting with '_' are not supported "
                   "(Python mangles or reserves them)", node)


class _Collector:
    def __init__(self, types: TypeTable, taken: set[str]) -> None:
        self.types = types
        self.taken = taken
        self.pending: list[tuple[UserType, ast.ClassDef]] = []
        self.pending_unions: list[tuple[str, list[ast.expr], ast.stmt]] = []

    def check_class_name(self, c: ast.ClassDef) -> None:
        if hasattr(builtins, c.name):
            raise _err(f"class '{c.name}' would shadow the builtin '{c.name}'", c)
        if c.type_params:
            raise _err("generic classes are not supported", c)
        if c.keywords and _record_style(c) != "typeddict":
            raise _err(f"class keywords ('{ast.unparse(c.keywords[0])}') are not supported", c)

    def declare_class(self, c: ast.ClassDef) -> None:
        self.check_class_name(c)
        style = _record_style(c)
        if style == "dataclass":
            _check_dataclass_decorator(c)
        elif c.decorator_list:
            raise _err(f"decorators are not supported on '{c.name}'", c.decorator_list[0])
        if style == "typeddict":
            for k in c.keywords:
                if not (k.arg == "total" and isinstance(k.value, ast.Constant) and k.value.value is True):
                    raise _err(f"'{c.name}': only total TypedDicts are supported (every key present)", c)
        if style == "enum":
            self.types.add(UserType(c.name, "enum", c.lineno, members=self.enum_members(c)))
            return
        t = UserType(c.name, "record", c.lineno, style=style)
        self.types.add(t)
        self.pending.append((t, c))

    def enum_members(self, c: ast.ClassDef) -> list[str]:
        members: list[str] = []
        values: list[tuple[type, object]] = []
        autos = 0
        for s in c.body:
            if _is_docstring(s) or isinstance(s, ast.Pass):
                continue
            if not (isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)):
                raise _err(f"enum '{c.name}' may only contain members ('NAME = value'); methods and other "
                           "statements are not supported", s)
            name = s.targets[0].id
            if name.startswith("_"):
                raise _err(f"enum member '{name}': names starting with '_' are not supported", s)
            if name in members:
                raise _err(f"enum member '{name}' is defined twice", s)
            v = s.value
            if (isinstance(v, ast.Call) and _dotted(v.func) in ("auto", "enum.auto") and not v.args
                    and not v.keywords):
                autos += 1
            elif isinstance(v, ast.Constant) and type(v.value) in (int, str):
                key = (type(v.value), v.value)
                if key in values:
                    raise _err(f"enum member '{name}' repeats the value {v.value!r}: Python makes it an alias of "
                               "an earlier member, which is not supported", s)
                values.append(key)
            else:
                raise _err(f"enum member '{name}' must be an int or str literal, or auto()", s)
            members.append(name)
        if autos and values:
            raise _err(f"enum '{c.name}' mixes auto() with explicit values (auto() could repeat one); "
                       "use one or the other", c)
        if not members:
            raise _err(f"enum '{c.name}' has no members", c)
        return members

    def declare_alias(self, name: str, value: ast.expr, s: ast.stmt) -> None:
        if hasattr(builtins, name):
            raise _err(f"type alias '{name}' would shadow the builtin '{name}'", s)
        if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "Literal":
            self.types.add(UserType(name, "literal", s.lineno, members=literal_values(value)))
            return
        arms = _union_arms(value)
        if arms is None:
            raise _err(f"type alias '{name}': only 'Literal[...]' and unions of frozen dataclasses are supported",
                       s)
        if not isinstance(s, ast.TypeAlias):
            # `Shape = Circle | Square` runs at import: its classes must already exist
            # (a PEP 695 `type` alias is evaluated lazily).
            for a in arms:
                if isinstance(a, ast.Name) and self.types.get(a.id) is None:
                    raise _err(f"union '{name}' uses '{a.id}' before it is defined (Python raises NameError)", a)
        self.types.add(UserType(name, "union", s.lineno,
                                variants=[a.id if isinstance(a, ast.Name) else "" for a in arms]))
        self.pending_unions.append((name, arms, s))

    def resolve_unions(self) -> None:
        for name, arms, s in self.pending_unions:
            seen: list[str] = []
            for a in arms:
                t = self.types.get(a.id) if isinstance(a, ast.Name) else None
                if t is None or t.kind != "record" or t.style != "dataclass":
                    raise _err(f"union '{name}': every arm must be a frozen dataclass, got '{ast.unparse(a)}'", a)
                if t.name in seen:
                    raise _err(f"union '{name}' lists '{t.name}' twice", a)
                if t.union is not None:
                    raise _err(f"'{t.name}' is already an arm of the union '{t.union}'; a class may belong to "
                               "one union only", a)
                t.union = name
                seen.append(t.name)
            if len(seen) < 2:
                raise _err(f"union '{name}' needs at least two arms", s)

    def resolve_fields(self) -> None:
        for t, c in self.pending:
            for s in c.body:
                if _is_docstring(s) or isinstance(s, ast.Pass):
                    continue
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    raise _err(f"methods are not supported in '{c.name}' (records are plain data; write a "
                               "module-level function)", s)
                if not (isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)):
                    raise _err(f"'{c.name}' may only declare fields ('name: type')", s)
                if s.value is not None:
                    raise _err(f"field '{s.target.id}' of '{c.name}': default values are not supported", s)
                fname = s.target.id
                _field_name(fname, s, c.name)
                if any(f == fname for f, _ in t.fields):
                    raise _err(f"field '{fname}' of '{c.name}' is declared twice", s)
                if _dotted(s.annotation) in ("ClassVar", "typing.ClassVar") or (
                        isinstance(s.annotation, ast.Subscript) and _dotted(s.annotation.value) == "ClassVar"):
                    raise _err(f"'{c.name}': class variables are not supported", s)
                t.fields.append((fname, from_annotation(s.annotation, self.types, self.taken)))


def collect(body: list[ast.stmt], taken: set[str]) -> tuple[TypeTable, list[ast.stmt]]:
    """The module's user types, and the statements that declared them."""
    types = TypeTable()
    col = _Collector(types, taken)
    used: list[ast.stmt] = []
    for s in body:
        if isinstance(s, ast.ClassDef):
            if types.get(s.name) is not None:
                raise _err(f"type '{s.name}' is defined twice", s)
            col.declare_class(s)
            used.append(s)
        elif is_type_alias(s):
            parts = alias_parts(s)
            assert parts is not None
            if types.get(parts[0]) is not None:
                raise _err(f"type '{parts[0]}' is defined twice", s)
            col.declare_alias(parts[0], parts[1], s)
            used.append(s)
    col.resolve_unions()
    col.resolve_fields()
    return types, used


def _field_info(name: str, ty: Any) -> dict[str, Any]:
    return {"name": name, **ty.typed()}


def type_decls(types: TypeTable) -> list[dict[str, Any]]:
    """Raw IR ``typeDecls`` (the shapes `lsc extract` produces for the TS equivalents)."""
    out: list[dict[str, Any]] = []
    for t in types.types.values():
        if t.kind == "record":
            if t.union is None:
                out.append({"name": t.name, "kind": "record", "fields": [_field_info(f, ty) for f, ty in t.fields]})
        elif t.kind in ("enum", "literal"):
            out.append({"name": t.name, "kind": "string-union", "values": list(t.members)})
        else:
            variants = []
            for v in t.variants:
                vt = types.get(v)
                assert vt is not None
                variants.append({"name": v, "fields": [_field_info(f, ty) for f, ty in vt.fields]})
            out.append({"name": t.name, "kind": "discriminated-union", "discriminant": TypeTable.DISCRIMINANT,
                        "variants": variants})
    return out
