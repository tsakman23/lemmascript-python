"""Types of the supported subset and their Raw IR spellings.

Raw IR (envelope version 2) carries each type twice: as type text
(``tsType``/``returnType``, for display and for the spec-type parser) and as a
structured ``Ty`` object (``type``/``returnTy``), which is what the engine
resolves. ``PyType.raw`` is the text and ``PyType.ty`` the ``Ty``. Python
``int`` maps to the engine's ``int`` (an unbounded integer, exactly Python's
semantics) rather than TS ``number``.

Text that the engine parses itself (quantifier ``varType``) must stay valid
for its ``parseSpecType``: ``int``, ``nat``, ``boolean``, ``int[]`` — never
``bool`` or ``list[int]``. That text cannot say "homogeneous tuple" (``[int,
int]`` parses as ``int[]``), so tuples only ever travel as a ``Ty``.

User types (M3) live in a ``TypeTable``: records (frozen dataclasses,
NamedTuples, TypedDicts), enums, ``Literal`` string unions and unions of
frozen dataclasses. A ``PyType`` names them by ``kind`` (``record``, ``enum``,
``literal``, ``union``) and ``name``; ``variant`` is a union value narrowed to
one class (by ``isinstance`` or a ``match`` arm), which only field access sees.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from lemmascript_python.errors import UnsupportedError
from lemmascript_python.reserved import RESERVED

#: PyType kinds naming a declared user type.
USER_KINDS = ("record", "enum", "literal", "union")


@dataclass(frozen=True)
class PyType:
    #: "int" | "bool" | "none" | "list" | "tuple" | "optional" | "record" | "enum" | "literal"
    #: | "union" | "variant" | "any" (spec-only: a name the engine resolves)
    kind: str
    elem: PyType | None = None  # "list" element, "optional" payload
    elems: tuple[PyType, ...] = ()  # "tuple" slots
    name: str = ""  # user type name; for "variant", the class
    union: str = ""  # "variant": the union it belongs to

    def __str__(self) -> str:
        if self.kind == "list":
            return f"list[{self.elem}]"
        if self.kind == "tuple":
            return f"tuple[{', '.join(map(str, self.elems))}]"
        if self.kind == "optional":
            return f"Optional[{self.elem}]"
        if self.kind in USER_KINDS or self.kind == "variant":
            return self.name
        return {"none": "None"}.get(self.kind, self.kind)

    @property
    def raw(self) -> str:
        """The Raw IR (TypeScript-syntax) type text."""
        if self.kind == "list":
            assert self.elem is not None
            inner = self.elem.raw
            return f"({inner})[]" if self.elem.kind == "optional" else f"{inner}[]"
        if self.kind == "tuple":
            return f"[{', '.join(e.raw for e in self.elems)}]"
        if self.kind == "optional":
            assert self.elem is not None
            return f"{self.elem.raw} | undefined"
        if self.kind in USER_KINDS:
            return self.name
        if self.kind == "variant":
            return self.union
        return {"int": "int", "bool": "boolean", "none": "void"}[self.kind]

    @property
    def ty(self) -> dict[str, Any]:
        """The Raw IR structured type (the engine's ``Ty``, tools/src/typedir.ts)."""
        if self.kind == "list":
            assert self.elem is not None
            return {"kind": "array", "elem": self.elem.ty}
        if self.kind == "tuple":
            # Structured, so the engine keeps a homogeneous `tuple[int, int]` a tuple.
            return {"kind": "tuple", "elems": [e.ty for e in self.elems]}
        if self.kind == "optional":
            # `absent` is left out: the default `undefined` sentinel, which `None` lowers to.
            assert self.elem is not None
            return {"kind": "optional", "inner": self.elem.ty}
        if self.kind in USER_KINDS:
            return {"kind": "user", "name": self.name}
        if self.kind == "variant":
            return {"kind": "user", "name": self.union}
        return {"int": {"kind": "int"}, "bool": {"kind": "bool"}, "none": {"kind": "void"}}[self.kind]

    @property
    def known(self) -> bool:
        """The type is fully known (no spec-only ``any`` inside), so it has a Raw IR spelling."""
        if self.elem is not None and not self.elem.known:
            return False
        if any(not e.known for e in self.elems):
            return False
        return self.kind != "any"

    @property
    def has_tuple(self) -> bool:
        """A tuple occurs in the type (its text form would not round-trip through ``parseSpecType``)."""
        if self.kind == "tuple":
            return True
        return (self.elem is not None and self.elem.has_tuple) or any(e.has_tuple for e in self.elems)

    def typed(self) -> dict[str, Any]:
        """``tsType`` and ``type`` fields for a Raw IR node declaring this type."""
        return {"tsType": self.raw, "type": self.ty}

    @property
    def is_list(self) -> bool:
        return self.kind == "list"

    @property
    def is_user(self) -> bool:
        return self.kind in USER_KINDS

    def widen(self) -> PyType:
        """The storage type of a value: a narrowed union arm is still a union value."""
        if self.kind == "variant":
            return PyType("union", name=self.union)
        return self


INT = PyType("int")
BOOL = PyType("bool")
NONE = PyType("none")
ANY = PyType("any")


def list_of(elem: PyType) -> PyType:
    return PyType("list", elem)


def tuple_of(*elems: PyType) -> PyType:
    return PyType("tuple", elems=tuple(elems))


def optional_of(inner: PyType) -> PyType:
    return PyType("optional", inner)


def user(kind: str, name: str) -> PyType:
    return PyType(kind, name=name)


# ── user type declarations ───────────────────────────────────────────

@dataclass
class UserType:
    name: str
    #: "record" | "enum" | "literal" | "union"
    kind: str
    line: int
    #: records: "dataclass" | "namedtuple" | "typeddict"
    style: str = ""
    #: records: fields in declaration order
    fields: list[tuple[str, PyType]] = field(default_factory=list)
    #: enums: member names; literals: the string values
    members: list[str] = field(default_factory=list)
    #: unions: the classes, in declaration order
    variants: list[str] = field(default_factory=list)
    #: records: the union this class is an arm of (it is then never a standalone type)
    union: str | None = None
    #: a name the frontend made up for an inline `Literal[...]` annotation
    synthetic: bool = False

    @property
    def pytype(self) -> PyType:
        return user(self.kind, self.name)

    def field_type(self, name: str) -> PyType | None:
        return next((t for f, t in self.fields if f == name), None)


class TypeTable:
    """The module's user types, by name."""

    #: The synthetic discriminant of a union of dataclasses. Python dispatches on
    #: the class, not a field; a name no Python field can have (``__lsc_`` names are
    #: reserved) keeps it apart from user fields. It never reaches the Dafny text:
    #: tag tests become `u.Circle?` and switches become `match`.
    DISCRIMINANT = "__lsc_class"

    def __init__(self) -> None:
        self.types: dict[str, UserType] = {}
        #: Names a module-level annotation may not use as a type, with the reason.
        self.not_types: dict[str, str] = {}

    def get(self, name: str) -> UserType | None:
        return self.types.get(name)

    def add(self, t: UserType) -> None:
        self.types[t.name] = t

    def literal_named(self, values: list[str], line: int, taken: set[str]) -> PyType:
        """The type of an inline ``Literal[...]``: an existing alias with exactly these
        values, else a synthetic string union (deterministically named)."""
        for t in self.types.values():
            if t.kind == "literal" and t.members == values:
                return t.pytype
        base = "Literal_" + "_".join("".join(c if c.isalnum() else "_" for c in v) or "empty" for v in values)
        name, k = base, 1
        while name in self.types or name in taken:
            k += 1
            name = f"{base}{k}"
        t = UserType(name, "literal", line, members=list(values), synthetic=True)
        self.add(t)
        return t.pytype

    def always_truthy(self, ty: PyType) -> bool:
        """Every value of ``ty`` is truthy in Python (so ``Optional[ty]`` truthiness means ``is not None``)."""
        if ty.kind in ("enum", "union", "variant"):
            return True  # plain Enum members and dataclass instances define no __bool__/__len__
        if ty.kind == "tuple":
            return len(ty.elems) > 0
        if ty.kind == "literal":
            t = self.get(ty.name)
            return t is not None and "" not in t.members
        if ty.kind == "record":
            t = self.get(ty.name)
            # A dataclass is always truthy; a NamedTuple / TypedDict is a tuple / dict: truthy iff non-empty.
            return t is not None and (t.style == "dataclass" or len(t.fields) > 0)
        return False


def _err(msg: str, node: ast.AST) -> UnsupportedError:
    return UnsupportedError(msg, getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _union_arms(node: ast.expr) -> list[ast.expr] | None:
    """``A | B | C`` or ``Union[A, B, C]`` → its arms (else None)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return (_union_arms(node.left) or [node.left]) + (_union_arms(node.right) or [node.right])
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "Union":
        return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    return None


def _reserved_literal_value(node: ast.Constant) -> str | None:
    """Why a ``Literal`` value cannot be a constructor name, if it cannot: the engine's model already
    defines that name (the preamble's ``Option`` has the constructors ``None`` and ``Some``)."""
    if node.value in RESERVED:
        return (f"Literal value {node.value!r} is reserved by the LemmaScript engine: values become "
                "constructor names, and the model already defines this one (e.g. Option's None/Some)")
    return None


def literal_values(node: ast.Subscript) -> list[str]:
    """The string values of ``Literal["a", "b"]`` (anything else is rejected)."""
    items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    out: list[str] = []
    for it in items:
        if not (isinstance(it, ast.Constant) and isinstance(it.value, str)):
            raise _err("only string values are supported in 'Literal[...]'", it)
        if it.value in out:
            raise _err(f"'Literal[...]' lists {it.value!r} twice", it)
        if not (it.value[:1].isascii() and it.value[:1].isalpha()):
            raise _err(f"Literal value {it.value!r} is not supported: values become constructor names, so each "
                       "must start with an ASCII letter", it)
        reserved = _reserved_literal_value(it)
        if reserved is not None:
            raise _err(reserved, it)
        out.append(it.value)
    return out


def from_annotation(node: ast.expr, types: TypeTable | None = None, taken: set[str] | None = None) -> PyType:
    """The ``PyType`` an annotation denotes (``types`` resolves user type names)."""
    if isinstance(node, ast.Name):
        if node.id == "int":
            return INT
        if node.id == "bool":
            return BOOL
        if node.id == "float":
            raise UnsupportedError(
                "'float' is not supported: Python floats round, so a proof about exact numbers "
                "would not hold for them (use int, and '//' for division)", node.lineno, node.col_offset)
        if types is not None:
            if node.id in types.not_types:
                raise _err(types.not_types[node.id], node)
            t = types.get(node.id)
            if t is not None:
                if t.union is not None:
                    raise _err(f"'{t.name}' is an arm of the union '{t.union}', so its values are '{t.union}' "
                               f"values; annotate with '{t.union}' (narrow with isinstance or match)", node)
                return t.pytype
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        # A forward reference ("Node"), as `from __future__ import annotations` makes every annotation.
        try:
            inner = ast.parse(node.value, mode="eval").body
        except SyntaxError:
            raise _err(f"invalid type '{node.value}'", node) from None
        for n in ast.walk(inner):
            if isinstance(n, ast.expr):
                n.lineno, n.col_offset = node.lineno, node.col_offset
        return from_annotation(inner, types, taken)
    if _is_none(node):
        return NONE
    arms = _union_arms(node)
    if arms is not None:
        nones = [a for a in arms if _is_none(a)]
        rest = [a for a in arms if not _is_none(a)]
        if len(nones) == 1 and len(rest) == 1:
            return _optional(from_annotation(rest[0], types, taken), node)
        if not nones:
            raise _err(f"name the union to use it: '{ast.unparse(node)}' must be a module-level alias "
                       "(e.g. 'Shape = Circle | Square') of frozen dataclasses", node)
        raise _err(f"type '{ast.unparse(node)}' is not supported", node)
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        head, sl = node.value.id, node.slice
        if head in ("list", "List") and not isinstance(sl, ast.Tuple):
            return list_of(from_annotation(sl, types, taken))
        if head == "Optional" and not isinstance(sl, ast.Tuple):
            return _optional(from_annotation(sl, types, taken), node)
        if head in ("tuple", "Tuple"):
            items = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            if any(isinstance(i, ast.Constant) and i.value is Ellipsis for i in items):
                raise _err(f"variable-length tuples ('{ast.unparse(node)}') are not supported; use a list", node)
            if len(items) < 2:
                raise _err(f"tuples need at least two elements ('{ast.unparse(node)}')", node)
            return tuple_of(*(from_annotation(i, types, taken) for i in items))
        if head == "Literal" and types is not None:
            return types.literal_named(literal_values(node), node.lineno, taken or set())
    raise UnsupportedError(f"type '{ast.unparse(node)}' is not supported yet", node.lineno, node.col_offset)


def _optional(inner: PyType, node: ast.expr) -> PyType:
    if inner.kind == "optional":
        raise _err(f"'{ast.unparse(node)}': an optional of an optional is the same optional in Python; "
                   "write it once", node)
    if inner == NONE:
        raise _err(f"type '{ast.unparse(node)}' is not supported", node)
    return optional_of(inner)


def from_type_text(text: str, line: int, types: TypeTable | None = None) -> PyType:
    """A type written inside an annotation comment (e.g. a quantifier binder)."""
    if text == "nat":
        return INT
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        raise UnsupportedError(f"invalid type '{text}'", line) from None
    for n in ast.walk(node):
        if isinstance(n, (ast.expr,)):
            n.lineno = line
            n.col_offset = 0
    return from_annotation(node, types)
