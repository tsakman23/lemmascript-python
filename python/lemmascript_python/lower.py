"""Typed lowering of Python function bodies and specs to Raw IR.

Every expression is typed from annotations and a small builtins table, and
lowered to a Raw IR construct whose *engine* semantics equal the Python
semantics. Where the engine's (JavaScript-flavoured) default differs, the
lowering is explicit: truthiness becomes a comparison, ``//`` and ``%``
become the floored ``floordiv``/``floormod`` ops, comparison chains become
conjunctions, slices clamp (the file always enables ``safe-slice``).
Anything else raises ``UnsupportedError``.

Lists are values in the model but shared references in Python. The
*fresh-local rule* (see ``_check_aliasing``) makes the difference
unobservable: only locals bound to fresh lists may be changed in place, and
such locals are never shared. Without mutation of shared values the
subset has no side effects, so re-evaluating a pure operand (``a ** 2`` →
``a * a``) is semantically safe.
"""
from __future__ import annotations

import ast
import builtins
import copy
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from lemmascript_python import specs
from lemmascript_python.annotations import LOOP_KEYWORDS, STATEMENT_KEYWORDS, Annotation
from lemmascript_python.errors import UnsupportedError
from lemmascript_python.pytypes import (
    ANY,
    BOOL,
    INT,
    NONE,
    PyType,
    TypeTable,
    UserType,
    from_annotation,
    from_type_text,
    list_of,
    tuple_of,
)

Raw = dict[str, Any]
Typed = tuple[Raw, PyType]

MAX_EXACT_NUM = 2 ** 53

#: List methods that change the list in place, and what the model does instead.
MUTATING_METHODS = {"append": "push", "extend": None}
UNSUPPORTED_LIST_METHODS = {"insert", "remove", "sort", "reverse", "clear", "index", "count", "copy"}
#: Every list method that changes its receiver (`binding_counts`: the variable is a mutable `let`).
CHANGES_RECEIVER = frozenset({"append", "extend", "pop", "insert", "remove", "sort", "reverse", "clear"})

#: A path a narrowing applies to: a variable, or a field chain on one (`p.f.g` → ("p", "f", "g")).
Path = tuple[str, ...]
Fact = tuple[Path, PyType]


def _err(msg: str, node: ast.AST) -> UnsupportedError:
    return UnsupportedError(msg, getattr(node, "lineno", 0), getattr(node, "col_offset", 0))


def var(name: str) -> Raw:
    return {"kind": "var", "name": name}


def num(value: int) -> Raw:
    if abs(value) <= MAX_EXACT_NUM:
        return {"kind": "num", "value": value}
    return {"kind": "bigint", "value": str(value)}


def binop(op: str, left: Raw, right: Raw) -> Raw:
    return {"kind": "binop", "op": op, "left": left, "right": right}


def unop(op: str, expr: Raw) -> Raw:
    return {"kind": "unop", "op": op, "expr": expr}


def field_(obj: Raw, name: str) -> Raw:
    return {"kind": "field", "obj": obj, "field": name}


def method(obj: Raw, name: str, *args: Raw) -> Raw:
    return {"kind": "call", "fn": field_(obj, name), "args": list(args)}


def math_call(name: str, *args: Raw) -> Raw:
    return {"kind": "call", "fn": field_(var("Math"), name), "args": list(args)}


def length(obj: Raw) -> Raw:
    return field_(obj, "length")


def conj(parts: list[Raw]) -> Raw:
    out = parts[0]
    for p in parts[1:]:
        out = binop("&&", out, p)
    return out


def string(value: str) -> Raw:
    return {"kind": "str", "value": value}


#: Python's `None` (an absent `Optional`): the engine's `undefined` sentinel, which the
#: `optional` Ty this frontend emits (no `absent` key) defaults to.
NONE_RAW: Raw = {"kind": "var", "name": "undefined"}


def has_call(raw: Any) -> bool:
    """A Raw IR expression contains a call (which the engine may lift, and which would run twice if duplicated)."""
    if isinstance(raw, dict):
        return raw.get("kind") == "call" or any(has_call(v) for v in raw.values())
    if isinstance(raw, list):
        return any(has_call(v) for v in raw)
    return False


@dataclass
class Signature:
    name: str
    params: list[tuple[str, PyType]]
    returns: PyType
    verified: bool = True


_ARITH = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "floordiv", ast.Mod: "floormod"}
_CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "===", ast.NotEq: "!=="}
_CMP_SRC = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


@dataclass
class _Frame:
    #: Names visible to Python code in this block.
    names: dict[str, PyType] = field(default_factory=dict)
    #: Names with a Raw IR `let` in this block (a loop variable stays declared after its loop).
    declared: dict[str, PyType] = field(default_factory=dict)
    ghosts: set[str] = field(default_factory=set)
    #: Binders (comprehension, quantifier) whose Raw IR name differs from the Python one.
    renames: dict[str, str] = field(default_factory=dict)
    #: Narrowings in force in this block: `x` after `x is not None` has the payload type, a union
    #: value after `isinstance(u, C)` / `case C(...)` is the arm `C` (a "variant" type).
    narrow: dict[Path, PyType] = field(default_factory=dict)


@dataclass
class _Loop:
    #: For a `for` desugared to a counted `while`: the counter increment that
    #: must run before each `continue`, as Python's iterator would.
    increment: Raw | None


@dataclass
class _Binding:
    fresh: bool
    node: ast.AST
    loop: bool = False  # bound by a for loop to an element of the iterated list


@dataclass
class _Use:
    shared: bool
    node: ast.AST


class FunctionLowerer:
    """Lowers one function: its body and its spec expressions."""

    def __init__(self, sig: Signature, functions: dict[str, Signature], verify_mode: bool,
                 binding_counts: Counter[str], annotations: list[Annotation] | None = None,
                 taken_names: set[str] | None = None, local_names: set[str] | None = None,
                 source_lines: list[str] | None = None, types: TypeTable | None = None,
                 imported: set[str] | None = None) -> None:
        self.sig = sig
        self.types = types if types is not None else TypeTable()
        self.imported = imported or set()
        #: id(ast.Match) → whether some case always matches (`always_exits` needs it).
        self.exhaustive_matches: dict[int, bool] = {}
        #: Variables known to be non-negative (`nat`, loop counters from a non-negative start):
        #: a list index over them needs no from-the-end reading.
        self.nat_names: set[str] = set()
        self.nonneg_counters: set[str] = set()
        self.functions = functions
        self.verify_mode = verify_mode
        self.binding_counts = binding_counts
        self.annotations = annotations or []
        self.taken = set(taken_names or ()) | {n for n, _ in sig.params}
        self.frames: list[_Frame] = [_Frame(dict(sig.params), dict(sig.params))]
        self.params = {n for n, _ in sig.params}
        # Every name the function binds anywhere: Python treats it as local to the
        # whole function, so it never refers to a module function or builtin.
        self.local_names = local_names if local_names is not None else set(self.params)
        self.source_lines = source_lines or []
        # Names whose first binding was in a block that has ended.
        self.expired: dict[str, int] = {}
        # Loop variables after their loop has ended.
        self.loop_expired: dict[str, int] = {}
        self.loop_vars: set[str] = set()
        self.loops: list[_Loop] = []
        self.iterating: list[str] = []
        #: Variables a `for` loop iterates by name: the model re-reads them, so they may not be rebound.
        self.iterated_vars: list[str] = []
        self.in_spec = False
        self.allow_result = False
        # Aliasing bookkeeping (lists only), checked once the body is lowered.
        self.bindings: dict[str, list[_Binding]] = {}
        self.uses: dict[str, list[_Use]] = {}
        self.mutations: dict[str, list[ast.AST]] = {}
        for p, t in sig.params:
            if t.is_list:
                self.bindings[p] = [_Binding(False, ast.Name(p, lineno=0, col_offset=0))]

    # ── names and scopes ─────────────────────────────────────

    def fresh(self, base: str) -> str:
        name, k = base, 1
        while name in self.taken:
            k += 1
            name = f"{base}{k}"
        self.taken.add(name)
        return name

    def lookup(self, name: str) -> PyType | None:
        for f in reversed(self.frames):
            if name in f.names:
                return f.names[name]
        return None

    def ir_name(self, name: str) -> str:
        """The Raw IR spelling of the visible binding ``name``."""
        for f in reversed(self.frames):
            if name in f.names:
                return f.renames.get(name, name)
        return name

    def binder(self, name: str, scope: list[ast.expr]) -> str:
        """The Raw IR name for a comprehension or quantifier variable ``name``.

        The engine assumes no binding in a function shadows another, and emits a
        comprehension over ``xs`` as ``x in xs`` without renaming (upstream PR #377).
        A binder visible as another binding is rejected by the callers; one that
        Python keeps apart because it lives in its own scope gets a fresh,
        deterministic name instead: a module function or a name used in ``scope``
        (the iterable, which Python evaluates outside the comprehension), and in
        code also any local of the function (TypeScript's block scoping makes the
        TS extractor rename a callback parameter named like a later local too).
        Spec binders keep their spelling otherwise, as upstream resolve does.
        """
        mentioned = {n.id for e in scope for n in ast.walk(e) if isinstance(n, ast.Name)}
        clash = name in self.functions or name in mentioned
        if not self.in_spec:
            clash = clash or name in self.local_names or name in self.params
        return self.fresh(name) if clash else name

    def declared(self, name: str) -> PyType | None:
        for f in reversed(self.frames):
            if name in f.declared:
                return f.declared[name]
        return None

    def is_ghost(self, name: str) -> bool:
        for f in reversed(self.frames):
            if name in f.names:
                return name in f.ghosts
        return False

    def push(self) -> None:
        self.frames.append(_Frame())

    def pop(self, line: int) -> None:
        for name in self.frames.pop().names:
            self.expired.setdefault(name, line)

    def hide_loop_var(self, name: str, line: int) -> None:
        # Unreadable after the loop in every enclosing block: Python leaves it at the
        # last element (or unchanged if the loop never ran), which the model doesn't track.
        for f in self.frames:
            f.names.pop(name, None)
        self.loop_vars.discard(name)
        self.loop_expired[name] = line

    # ── narrowing ────────────────────────────────────────────

    def narrowing(self, path: Path) -> PyType | None:
        for f in reversed(self.frames):
            if path in f.narrow:
                return f.narrow[path]
        return None

    def drop_narrowing(self, name: str) -> None:
        """``name`` changes: no narrowing of it (or of a field path on it) holds any more, in any
        enclosing block either (after the change, the value there may be anything)."""
        for f in self.frames:
            for p in [p for p in f.narrow if p[0] == name]:
                del f.narrow[p]

    @contextmanager
    def assuming(self, facts: list[Fact]) -> Iterator[None]:
        """Lower a sub-expression where ``facts`` hold (the right of `and`, a conditional's branch)."""
        self.frames.append(_Frame(narrow=dict(facts)))
        try:
            yield
        finally:
            self.frames.pop()

    def path_of(self, node: ast.expr) -> Path | None:
        """``node`` as an access path on a variable (``x``, ``p.f``, ``d["k"]`` of a TypedDict), or None."""
        if isinstance(node, ast.Name):
            if self.lookup(node.id) is not None:
                return (node.id,)
            return ("result",) if node.id == "result" and self.in_spec and self.allow_result else None
        if isinstance(node, ast.Attribute):
            base = self.path_of(node.value)
            return base + (node.attr,) if base is not None else None
        if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)):
            base = self.path_of(node.value)
            return base + (node.slice.value,) if base is not None else None
        return None

    def path_type(self, node: ast.expr) -> PyType | None:
        """The current (narrowed) type of an access path, without lowering it."""
        p = self.path_of(node)
        if p is None:
            return None
        nt = self.narrowing(p)
        if nt is not None:
            return nt
        if isinstance(node, ast.Name):
            return self.lookup(node.id) if p != ("result",) or self.lookup("result") else self.sig.returns
        assert isinstance(node, (ast.Attribute, ast.Subscript))
        bt = self.path_type(node.value)
        decl = self.record_decl(bt) if bt is not None else None
        return decl.field_type(p[-1]) if decl is not None else None

    def record_decl(self, ty: PyType) -> UserType | None:
        """The record declaration whose fields a value of ``ty`` has (a record, or a narrowed union arm)."""
        if ty.kind in ("record", "variant"):
            return self.types.get(ty.name)
        return None

    def facts(self, node: ast.expr, positive: bool) -> list[Fact]:
        """Narrowings that hold where ``node`` is true (``positive``) or false: ``x is not None``,
        ``isinstance(u, C)``, truthiness of an always-truthy optional, through ``and``/``or``/``not``."""
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And) == positive:
                return [f for v in node.values for f in self.facts(v, positive)]
            return []
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.facts(node.operand, not positive)
        if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot))):
            a, b = node.left, node.comparators[0]
            subject = a if _is_none(b) else b if _is_none(a) else None
            present = isinstance(node.ops[0], ast.IsNot) == positive
            if subject is not None and present:
                return self.present_fact(subject)
            return []
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "isinstance"
                and self.lookup("isinstance") is None and len(node.args) == 2 and not node.keywords
                and isinstance(node.args[1], ast.Name)):
            p = self.path_of(node.args[0])
            ut = self.path_type(node.args[0])
            if p is None or ut is None or ut.widen().kind != "union":
                return []
            u = self.types.get(ut.widen().name)
            assert u is not None
            cls = node.args[1].id
            if positive:
                return [(p, PyType("variant", name=cls, union=u.name))] if cls in u.variants else []
            rest = [v for v in u.variants if v != cls]
            if ut.kind == "variant":
                rest = [v for v in rest if v == ut.name]
            return [(p, PyType("variant", name=rest[0], union=u.name))] if len(rest) == 1 else []
        if positive:
            t = self.path_type(node)
            if t is not None and t.kind == "optional" and t.elem is not None and self.types.always_truthy(t.elem):
                return self.present_fact(node)
        return []

    def present_fact(self, node: ast.expr) -> list[Fact]:
        p = self.path_of(node)
        t = self.path_type(node)
        if p is None or t is None or t.kind != "optional":
            return []
        assert t.elem is not None
        return [(p, t.elem)]

    # ── annotations inside the body ──────────────────────────

    def claim(self, keywords: frozenset[str], lo: int, hi: int, col: int | None = None,
              min_col: int | None = None) -> list[Annotation]:
        out = []
        for a in self.annotations:
            if a.claimed or a.keyword not in keywords or not (lo < a.line < hi):
                continue
            if col is not None and a.col != col:
                continue
            if min_col is not None and a.col <= min_col:
                continue
            a.claimed = True
            out.append(a)
        return out

    def statement_annotation(self, a: Annotation) -> Raw:
        if a.keyword == "assert":
            return {"kind": "assert", "expr": self.spec(a.text, a.line), "line": a.line}
        # ghost: `#@ ghost x: T = E` declares, `#@ ghost x = E` assigns.
        text = a.text
        target, eq, init = text.partition("=")
        if not eq or init.startswith("="):
            raise UnsupportedError("'#@ ghost' is written '#@ ghost x: T = E' or '#@ ghost x = E'", a.line, a.col)
        name, colon, ty_text = target.partition(":")
        name = name.strip()
        if not name.isidentifier():
            raise UnsupportedError(f"invalid ghost variable name '{name}'", a.line, a.col)
        declared_ty = from_type_text(ty_text.strip(), a.line, self.types) if colon else None
        value, vty = self.spec_typed(init.strip(), a.line, declared_ty or self.lookup(name))
        if colon:
            assert declared_ty is not None
            ty = declared_ty
            # Visible, or still declared in the model (a loop variable after its loop).
            if self.lookup(name) is not None or self.declared(name) is not None:
                raise UnsupportedError(f"ghost variable '{name}' would shadow the variable '{name}' that is already "
                                       "bound here; use a new name", a.line, a.col)
            self.check_type(vty, ty, a, f"ghost '{name}' is declared '{ty}' and is assigned")
            self.frames[-1].names[name] = ty
            self.frames[-1].declared[name] = ty
            self.frames[-1].ghosts.add(name)
            self.taken.add(name)
            # HOOK(external-frontend): a ghost `let` carries a structured `type` (the text alone would
            # turn a homogeneous tuple into a sequence).
            return {"kind": "ghostLet", "name": name, **ty.typed(), "init": value, "line": a.line}
        existing = self.lookup(name)
        if existing is None or not self.is_ghost(name):
            raise UnsupportedError(f"'#@ ghost {name} = ...' assigns an undeclared ghost variable; "
                                   f"declare it with '#@ ghost {name}: T = ...'", a.line, a.col)
        self.check_type(vty, existing, a, f"ghost '{name}' has type '{existing}' and is assigned")
        self.drop_narrowing(name)
        return {"kind": "ghostAssign", "target": name, "value": value, "line": a.line}

    # ── statements ───────────────────────────────────────────

    def body(self, stmts: list[ast.stmt], start: int, boundary: int) -> list[Raw]:
        """Lower a block, interleaving the `#@ assert` / `#@ ghost` lines placed between its statements.

        ``start`` is the line the block's header is on; ``boundary`` the first line after the block.
        """
        out: list[Raw] = []
        if not stmts:
            return out  # an absent `else`: it owns no annotations
        indent = stmts[0].col_offset
        prev_end = start
        for i, s in enumerate(stmts):
            for a in self.claim(STATEMENT_KEYWORDS, prev_end, s.lineno, col=indent):
                out.append(self.statement_annotation(a))
            nxt = stmts[i + 1].lineno if i + 1 < len(stmts) else boundary
            out.extend(self.stmt(s, nxt))
            prev_end = s.end_lineno or s.lineno
        for a in self.claim(STATEMENT_KEYWORDS, prev_end, boundary, col=indent):
            out.append(self.statement_annotation(a))
        return out

    def nested(self, stmts: list[ast.stmt], start: int, boundary: int, line: int,
               facts: list[Fact] | None = None) -> list[Raw]:
        self.push()
        self.frames[-1].narrow.update(facts or [])
        try:
            return self.body(stmts, start, boundary)
        finally:
            self.pop(line)

    def stmt(self, s: ast.stmt, boundary: int) -> list[Raw]:
        line = s.lineno
        if isinstance(s, ast.Pass):
            return []
        if isinstance(s, ast.Return):
            return [self.return_(s)]
        if isinstance(s, ast.Assign):
            if len(s.targets) != 1:
                raise _err("chained assignment is not supported", s)
            t = s.targets[0]
            if isinstance(t, ast.Subscript):
                return [self.set_item(t, s.value, s)]
            if isinstance(t, ast.Attribute):
                raise _err(f"cannot assign the field '{ast.unparse(t)}': records are immutable "
                           "(build a new one, e.g. with dataclasses.replace)", s)
            if isinstance(t, (ast.Tuple, ast.List)):
                return self.unpack(t, s.value, s)
            if not isinstance(t, ast.Name):
                raise _err("only assignment to a single name is supported yet", s)
            return self.bind(t.id, None, s.value, s)
        if isinstance(s, ast.AnnAssign):
            if not isinstance(s.target, ast.Name):
                raise _err("only assignment to a single name is supported yet", s)
            if s.value is None:
                raise _err(f"'{s.target.id}' needs an initial value", s)
            return self.bind(s.target.id, self.annotation(s.annotation), s.value, s)
        if isinstance(s, ast.AugAssign):
            return [self.aug_assign(s)]
        if isinstance(s, ast.If):
            cond = self.cond(s.test)
            else_ln = self.else_line(s) if s.orelse else boundary
            then = self.nested(s.body, line, else_ln, s.end_lineno or line, self.facts(s.test, True))
            else_ = self.nested(s.orelse, else_ln, boundary, s.end_lineno or line, self.facts(s.test, False))
            if not s.orelse and always_exits(s.body, self.exhaustive_matches):
                # Early exit (`if x is None: return ...`): the rest of the block runs only when the test failed.
                self.frames[-1].narrow.update(self.facts(s.test, False))
            return [{"kind": "if", "cond": cond, "then": then, "else": else_, "line": line}]
        if isinstance(s, ast.Raise):
            return [{"kind": "throw", "line": line}]
        if isinstance(s, ast.Assert):
            out = [{"kind": "if", "cond": unop("!", self.cond(s.test)), "then": [{"kind": "throw", "line": line}],
                    "else": [], "line": line}]
            self.frames[-1].narrow.update(self.facts(s.test, True))  # past the assert, its test held
            return out
        if isinstance(s, ast.Expr):
            return self.expr_stmt(s)
        if isinstance(s, ast.While):
            return [self.while_(s, boundary)]
        if isinstance(s, ast.For):
            return self.for_(s, boundary)
        if isinstance(s, ast.Break):
            return [{"kind": "break", "line": line}]
        if isinstance(s, ast.Continue):
            loop = self.loops[-1]
            inc = [dict(loop.increment, line=loop.increment["line"])] if loop.increment else []
            return [*inc, {"kind": "continue", "line": line}]
        if isinstance(s, ast.AsyncFor):
            raise _err("'async for' is not supported", s)
        if isinstance(s, (ast.Try, ast.TryStar)):
            raise _err("'try' is not supported (exceptions are modelled only as unreachable 'raise')", s)
        if isinstance(s, (ast.With, ast.AsyncWith)):
            raise _err("'with' is not supported", s)
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise _err("nested functions are not supported", s)
        if isinstance(s, ast.ClassDef):
            raise _err("nested classes are not supported", s)
        if isinstance(s, (ast.Global, ast.Nonlocal)):
            raise _err(f"'{type(s).__name__.lower()}' is not supported", s)
        if isinstance(s, ast.Match):
            return self.match_(s, boundary)
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            raise _err("imports inside functions are not supported", s)
        if isinstance(s, ast.Delete):
            raise _err("'del' is not supported yet", s)
        raise _err(f"'{type(s).__name__}' statements are not supported", s)

    def else_line(self, s: ast.If) -> int:
        """The line of the `else:` / `elif` that starts ``s.orelse`` (the AST does not record it)."""
        first = s.orelse[0]
        if isinstance(first, ast.If) and self.line_text(first.lineno).lstrip().startswith("elif"):
            return first.lineno
        for ln in range((s.body[-1].end_lineno or s.body[-1].lineno) + 1, first.lineno + 1):
            text = self.line_text(ln)
            if text.lstrip().startswith("else") and len(text) - len(text.lstrip()) == s.col_offset:
                return ln
        return first.lineno

    def line_text(self, ln: int) -> str:
        return self.source_lines[ln - 1] if 0 < ln <= len(self.source_lines) else ""

    def annotation(self, node: ast.expr) -> PyType:
        return from_annotation(node, self.types, self.taken)

    def return_(self, s: ast.Return) -> Raw:
        want = self.sig.returns
        if s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None):
            if want.kind == "optional":
                return {"kind": "return", "value": dict(NONE_RAW), "line": s.lineno}
            if want != NONE:
                raise _err(f"'{self.sig.name}' must return '{want}'", s)
            raise _err("functions returning None are not supported yet", s)
        value, ty = self.expr(s.value, want, share=False)
        self.expect(ty, want, s.value, f"'{self.sig.name}' returns")
        return {"kind": "return", "value": value, "line": s.lineno}

    def bind(self, name: str, annotated: PyType | None, value_node: ast.expr, s: ast.stmt) -> list[Raw]:
        self.check_bindable(name, s)
        existing = self.lookup(name)
        out: list[Raw] = []
        popped = self.pop_parts(value_node, s)
        shrink: Raw | None = None
        if popped is not None:
            # `x = xs.pop()`: bind the last element, then shrink the list. (`x` cannot be `xs`
            # itself: a list never has the type of its own elements.)
            value, ty, shrink = popped
            fresh = False
        else:
            value, ty = self.expr(value_node, annotated or existing)
            fresh = _is_fresh(value_node)
        target = annotated or existing
        if target is not None and target.kind == "optional" and value["kind"] == "index" and ty.kind != "optional":
            # The engine reads `let o: T | undefined = xs[i]` as JavaScript's unchecked index (absent
            # when out of range); Python raises IndexError. Read the element into a local of its own
            # type first, where the index is checked, then store it into the optional.
            ty = ty.widen()
            tmp = self.fresh("_item")
            self.frames[-1].declared[tmp] = ty
            out.append({"kind": "let", "name": tmp, "mutable": False, **ty.typed(), "init": value, "line": s.lineno})
            value = var(tmp)
        out.append(self.bind_value(name, annotated, value, ty, fresh, value_node, s))
        if shrink is not None:
            out.append(shrink)
        return out

    def check_bindable(self, name: str, s: ast.AST) -> None:
        if name in self.iterated_vars:
            raise _err(f"'{name}' is reassigned inside a loop over it (Python keeps iterating the "
                       "original list); use a new variable", s)
        if name in self.loop_vars:
            raise _err(f"cannot assign the loop variable '{name}' inside its loop "
                       "(Python would not change the iteration)", s)
        if self.is_ghost(name):
            raise _err(f"ghost variable '{name}' cannot be assigned in code; use '#@ ghost {name} = ...'", s)

    def bind_value(self, name: str, annotated: PyType | None, value: Raw, ty: PyType, fresh: bool,
                   value_node: ast.AST, s: ast.stmt | ast.pattern) -> Raw:
        """Bind ``name`` to an already lowered ``value``: a new `let`, or an `assign` to the visible binding."""
        existing = self.lookup(name)
        ty = ty.widen()
        if ty.is_list:
            self.bindings.setdefault(name, []).append(_Binding(fresh, s))
        self.drop_narrowing(name)
        if existing is not None:
            if annotated is not None:
                raise _err(f"'{name}' is already bound; annotate only its first assignment", s)
            self.expect(ty, existing, value_node, f"'{name}' has type '{existing}' and is assigned")
            return {"kind": "assign", "target": name, "value": value, "line": s.lineno}
        if annotated is not None:
            self.expect(ty, annotated, value_node, f"'{name}' is annotated '{annotated}' and is assigned")
            ty = annotated
        if ty in (ANY, NONE):
            raise _err(f"cannot infer a type for '{name}'; annotate it", s)
        prior = self.declared(name)
        self.frames[-1].names[name] = ty
        self.loop_expired.pop(name, None)
        if prior is not None:
            # Already declared in Raw IR (a loop variable after its loop): reuse it.
            self.expect(ty, prior, value_node, f"'{name}' was a '{prior}' loop variable and is assigned")
            return {"kind": "assign", "target": name, "value": value, "line": s.lineno}
        self.frames[-1].declared[name] = ty
        self.taken.add(name)
        return {"kind": "let", "name": name, "mutable": self.binding_counts[name] > 1, **ty.typed(),
                "init": value, "line": s.lineno}

    def unpack(self, target: ast.Tuple | ast.List, value_node: ast.expr, s: ast.Assign) -> list[Raw]:
        """``a, b = t``: Python evaluates the right side once, then binds each name. The names must be
        new: rebinding (``a, b = b, a``) would need a simultaneous assignment the model lacks."""
        names: list[str] = []
        for e in target.elts:
            if not isinstance(e, ast.Name):
                raise _err("tuple unpacking binds plain names only (no starred, nested or subscript targets)", s)
            names.append(e.id)
        real = [n for n in names if n != "_" or self.lookup(n) is not None]
        for n in real:
            if real.count(n) > 1:
                raise _err(f"tuple unpacking binds '{n}' twice", s)
            self.check_bindable(n, s)
            if self.lookup(n) is not None or self.declared(n) is not None:
                raise _err(f"tuple unpacking must bind new names; '{n}' is already bound", s)
        out: list[Raw] = []
        if isinstance(value_node, ast.Tuple):
            if len(value_node.elts) != len(names):
                raise _err(f"unpacking {len(value_node.elts)} values into {len(names)} names", s)
            parts = [self.expr(e) for e in value_node.elts]
            for n, e, (raw, ty) in zip(names, value_node.elts, parts):
                if n in real:
                    out.append(self.bind_value(n, None, raw, ty, _is_fresh(e), e, s))
            return out
        raw, ty = self.expr(value_node)
        if ty.kind == "record":
            raise _err(f"unpacking a '{ty}' record is not supported; read its fields by name", s)
        if ty.kind != "tuple":
            raise _err(f"only a tuple can be unpacked, got '{ty}'", s)
        if len(ty.elems) != len(names):
            raise _err(f"unpacking a '{ty}' into {len(names)} names", s)
        if raw["kind"] != "var":
            tmp = self.fresh("_tuple")
            self.frames[-1].declared[tmp] = ty
            out.append({"kind": "let", "name": tmp, "mutable": False, **ty.typed(), "init": raw, "line": s.lineno})
            raw = var(tmp)
        for i, (n, ety) in enumerate(zip(names, ty.elems)):
            if n in real:
                out.append(self.bind_value(n, None, {"kind": "index", "obj": raw, "idx": num(i)}, ety, False,
                                           value_node, s))
        return out

    # ── match ────────────────────────────────────────────────

    def match_(self, s: ast.Match, boundary: int) -> list[Raw]:
        """``match`` on an enum, a ``Literal`` type or a union of dataclasses → a Raw IR ``switch``.

        Python tries the cases in order and falls through silently when none matches, exactly as a
        switch with an empty default does. Each case is a value pattern (``Color.RED``, ``"a"``), a
        class pattern whose sub-patterns are capture names or ``_`` (``Circle(r=r)``), an ``|`` of
        those, or the wildcard ``_``; guards and other patterns are rejected.
        """
        out: list[Raw] = []
        subj = s.subject
        sraw, sty = self.expr(subj, share=False)
        sty = sty.widen()
        if sty.kind not in ("enum", "literal", "union"):
            raise _err(f"'match' is supported on an enum, a Literal type or a union of dataclasses, got '{sty}'",
                       subj)
        decl = self.types.get(sty.name)
        assert decl is not None
        path = self.path_of(subj)
        if path is None or len(path) != 1:
            name = self.fresh("_subject")
            self.frames[-1].declared[name] = sty
            out.append({"kind": "let", "name": name, "mutable": False, **sty.typed(), "init": sraw,
                        "line": s.lineno})
            sraw, path = var(name), None
        universe = decl.variants if sty.kind == "union" else decl.members
        seen: list[str] = []
        cases: list[Raw] = []
        default: list[Raw] = []
        exhaustive = False
        for i, c in enumerate(s.cases):
            nxt = s.cases[i + 1].pattern.lineno if i + 1 < len(s.cases) else boundary
            if c.guard is not None:
                raise _err("guards ('case ... if ...') are not supported", c.guard)
            pat = c.pattern
            if isinstance(pat, ast.MatchAs) and pat.pattern is None:
                if pat.name is not None:
                    raise _err(f"a capture pattern ('case {pat.name}:') is not supported; use 'case _:'", pat)
                if i + 1 < len(s.cases):
                    # CPython refuses to compile this (the remaining cases are unreachable); the switch
                    # would instead try them first.
                    raise _err("'case _' must be the last case (it makes the remaining cases unreachable)", pat)
                default = self.nested(c.body, pat.lineno, nxt, c.body[-1].end_lineno or pat.lineno)
                exhaustive = True
                continue
            alts = pat.patterns if isinstance(pat, ast.MatchOr) else [pat]
            labels: list[str] = []
            captures: list[tuple[str, str, ast.pattern]] = []
            for alt in alts:
                label, caps = self.case_label(alt, sty, decl, len(alts) > 1)
                if label in seen or label in labels:
                    raise _err(f"case '{label}' is already handled above (Python would never reach this one)", alt)
                labels.append(label)
                captures.extend(caps)
            seen.extend(labels)
            facts: list[Fact] = []
            if sty.kind == "union" and len(labels) == 1 and path is not None:
                facts = [(path, PyType("variant", name=labels[0], union=decl.name))]
            body = self.case_body(c, sraw, sty, labels, captures, facts, nxt)
            for k, label in enumerate(labels):
                cases.append({"label": label, "body": body if k == 0 else copy.deepcopy(body)})
        if set(universe) <= set(seen):
            exhaustive = True
        if not default:
            # No case (or an empty `case _`) for the rest: Python does nothing for them. Spelled out as
            # empty cases, the engine's `match` stays exhaustive without a default arm.
            cases.extend({"label": m, "body": []} for m in universe if m not in seen)
        self.exhaustive_matches[id(s)] = exhaustive
        out.append({"kind": "switch", "expr": sraw,
                    "discriminant": TypeTable.DISCRIMINANT if sty.kind == "union" else "",
                    "cases": cases, "defaultBody": default, "line": s.lineno})
        return out

    def case_label(self, pat: ast.pattern, sty: PyType, decl: UserType,
                   in_or: bool) -> tuple[str, list[tuple[str, str, ast.pattern]]]:
        """The switch label a case pattern selects, and its captures (name, field, node)."""
        if sty.kind == "enum" and isinstance(pat, ast.MatchValue):
            v = pat.value
            if (isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == decl.name
                    and v.attr in decl.members):
                return v.attr, []
        if sty.kind == "literal" and isinstance(pat, ast.MatchValue):
            v = pat.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                if v.value not in decl.members:
                    raise _err(f"{v.value!r} is not a value of '{decl.name}'", pat)
                return v.value, []
        if sty.kind == "union" and isinstance(pat, ast.MatchClass) and isinstance(pat.cls, ast.Name):
            cls = pat.cls.id
            if cls not in decl.variants:
                raise _err(f"'{cls}' is not an arm of '{decl.name}'", pat)
            ct = self.types.get(cls)
            assert ct is not None
            fields = [f for f, _ in ct.fields]
            if len(pat.patterns) > len(fields):
                raise _err(f"'{cls}' has {len(fields)} field(s); the pattern gives {len(pat.patterns)}", pat)
            subs = list(zip(fields, pat.patterns)) + list(zip(pat.kwd_attrs, pat.kwd_patterns))
            caps: list[tuple[str, str, ast.pattern]] = []
            for fname, sub in subs:
                if fname not in fields:
                    raise _err(f"'{cls}' has no field '{fname}'", sub)
                if not (isinstance(sub, ast.MatchAs) and sub.pattern is None):
                    raise _err("only capture names and '_' are supported inside a class pattern "
                               f"(got '{ast.unparse(sub)}')", sub)
                if sub.name is not None:
                    if in_or:
                        raise _err("captures are not supported in an '|' pattern", sub)
                    caps.append((sub.name, fname, sub))
            names = [n for n, _, _ in caps]
            for n, _, node in caps:
                if names.count(n) > 1:
                    raise _err(f"'{n}' is captured twice", node)
            if len(set(f for _, f in subs)) != len(subs):
                raise _err("a field is matched twice", pat)
            return cls, caps
        raise _err(f"case pattern '{ast.unparse(pat)}' is not supported for a '{sty}' subject", pat)

    def case_body(self, c: ast.match_case, sraw: Raw, sty: PyType, labels: list[str],
                  captures: list[tuple[str, str, ast.pattern]], facts: list[Fact], boundary: int) -> list[Raw]:
        self.push()
        self.frames[-1].narrow.update(facts)
        try:
            pre: list[Raw] = []
            if captures:
                ct = self.types.get(labels[0])
                assert ct is not None
                for name, fname, node in captures:
                    if sraw["kind"] == "var" and name == sraw["name"]:
                        raise _err(f"capturing into the match subject '{name}' is not supported; "
                                   "use a new name", node)
                    fty = ct.field_type(fname)
                    assert fty is not None
                    self.check_bindable(name, node)
                    pre.append(self.bind_value(name, None, field_(sraw, fname), fty, False, node, node))
            return pre + self.body(c.body, c.pattern.lineno, boundary)
        finally:
            self.pop(c.body[-1].end_lineno or c.pattern.lineno)

    def aug_assign(self, s: ast.AugAssign) -> Raw:
        if isinstance(s.target, ast.Subscript):
            elem = self.static_type(s.target)
            if elem is not None and elem.is_list:
                raise _err("'+=' on an element that is a list changes that inner list in place "
                           "(Python calls its __iadd__); write 'xs[i] = xs[i] + ys' instead", s)
            cur = ast.Subscript(s.target.value, s.target.slice, ast.Load(), lineno=s.lineno, col_offset=s.col_offset)
            new = ast.BinOp(cur, s.op, s.value, lineno=s.lineno, col_offset=s.col_offset)
            return self.set_item(s.target, new, s)
        if not isinstance(s.target, ast.Name):
            raise _err("only assignment to a single name is supported yet", s)
        name = s.target.id
        self.no_ghost(name, s)
        self.drop_narrowing(name)
        ty = self.lookup(name)
        if name in self.loop_vars and not (ty is not None and ty.is_list):
            raise _err(f"cannot assign the loop variable '{name}' inside its loop "
                       "(Python would not change the iteration)", s)
        if ty is None:
            raise _err(f"'{name}' is assigned with '{ast.unparse(s)}' before it is bound", s)
        if ty.is_list:
            if not isinstance(s.op, ast.Add):
                raise _err(f"'{ast.unparse(s)}' is not supported on lists", s)
            # `xs += ys` extends xs in place (unlike `xs = xs + ys`).
            self.mutate(name, s)
            other, oty = self.expr(s.value, ty, share=False)
            self.expect(oty, ty, s.value, f"'{name} +=' gets")
            return {"kind": "assign", "target": name, "value": binop("arrayConcat", var(name), other), "line": s.lineno}
        value, _ = self.arith(s.op, (var(name), ty), self.expr(s.value), s)
        return {"kind": "assign", "target": name, "value": value, "line": s.lineno}

    def set_item(self, target: ast.Subscript, value_node: ast.expr, s: ast.stmt) -> Raw:
        if not isinstance(target.value, ast.Name):
            raise _err("nested in-place modification (e.g. 'a[i][j] = v') is not supported", s)
        name = target.value.id
        self.no_ghost(name, s)
        ty = self.lookup(name)
        if ty is not None and ty.kind == "record":
            raise _err(f"cannot assign '{ast.unparse(target)}': records are immutable in the model "
                       "(build a new one)", s)
        if ty is None or not ty.is_list:
            raise _err(f"item assignment needs a list, got '{name}'", s)
        assert ty.elem is not None
        if isinstance(target.slice, ast.Slice):
            raise _err("slice assignment is not supported", s)
        self.mutate(name, s)
        idx = self.index_expr(var(name), target.slice)
        value, vty = self.expr(value_node, ty.elem)
        self.expect(vty, ty.elem, value_node, f"'{name}[...]' holds '{ty.elem}' and is assigned")
        return {"kind": "assign", "target": name, "value": method(var(name), "with", idx, value), "line": s.lineno}

    def expr_stmt(self, s: ast.Expr) -> list[Raw]:
        c = s.value
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute):
            recv, meth = c.func.value, c.func.attr
            rty = self.static_type(recv)
            if rty is not None and rty.kind == "optional" and rty.elem is not None and rty.elem.is_list:
                raise _err(f"changing an optional list in place ('{ast.unparse(c)}') is not supported", s)
            if rty is not None and rty.is_list:
                if not isinstance(recv, ast.Name):
                    raise _err(f"nested in-place modification (e.g. 'a[i].{meth}(...)') is not supported", s)
                if meth in UNSUPPORTED_LIST_METHODS:
                    raise _err(f"'{meth}' is not supported yet", s)
                if meth in MUTATING_METHODS:
                    return [self.list_mutation(recv.id, rty, meth, c, s)]
                popped = self.pop_parts(c, s)
                if popped is not None:
                    # Python raises IndexError on an empty list, so the popped value is still read
                    # (into an unused local): the checked index makes the model require a non-empty list.
                    value, ty, shrink = popped
                    name = self.fresh("_popped")
                    self.frames[-1].declared[name] = ty
                    return [{"kind": "let", "name": name, "mutable": False, **ty.typed(), "init": value,
                             "line": s.lineno}, shrink]
        raise _err("expression statements are not supported (verified code has no side effects)", s)

    def list_mutation(self, name: str, ty: PyType, meth: str, c: ast.Call, s: ast.stmt) -> Raw:
        assert ty.elem is not None
        self.no_ghost(name, s)
        if c.keywords or len(c.args) != 1:
            raise _err(f"'{meth}' takes one positional argument", s)
        self.mutate(name, s)
        if meth == "append":
            arg, aty = self.expr(c.args[0], ty.elem)
            self.expect(aty, ty.elem, c.args[0], f"'{name}.append' gets")
            return {"kind": "expr", "expr": method(var(name), "push", arg), "line": s.lineno}
        arg, aty = self.expr(c.args[0], ty, share=False)
        self.expect(aty, ty, c.args[0], f"'{name}.extend' gets")
        return {"kind": "assign", "target": name, "value": binop("arrayConcat", var(name), arg), "line": s.lineno}

    def no_ghost(self, name: str, node: ast.AST) -> None:
        if self.is_ghost(name):
            raise _err(f"ghost variable '{name}' cannot be changed by code; use '#@ ghost {name} = ...'", node)

    def mutate(self, name: str, node: ast.AST) -> None:
        if name in self.iterating:
            raise _err(f"'{name}' is modified inside a loop over it", node)
        self.drop_narrowing(name)
        self.mutations.setdefault(name, []).append(node)

    # ── loops ────────────────────────────────────────────────

    def loop_specs(self, loop: ast.While | ast.For) -> tuple[list[Raw], Raw | None, Raw | None]:
        first = loop.body[0].lineno
        invariants: list[Raw] = []
        decreases: Raw | None = None
        done_with: Raw | None = None
        for a in self.claim(LOOP_KEYWORDS, loop.lineno, first, min_col=loop.col_offset):
            if a.keyword == "invariant":
                invariants.append(self.spec(a.text, a.line))
            elif a.keyword == "decreases":
                decreases = self.spec_value(a.text, a.line)
            else:
                done_with = self.spec(a.text, a.line)
        return invariants, decreases, done_with

    def while_(self, s: ast.While, boundary: int) -> Raw:
        if s.orelse:
            raise _err("'while ... else' is not supported", s)
        self.unnarrow_assigned(s.body)
        cond = self.cond(s.test)
        invariants, decreases, done_with = self.loop_specs(s)
        self.loops.append(_Loop(None))
        try:
            body = self.nested(s.body, s.lineno, boundary, s.end_lineno or s.lineno, self.facts(s.test, True))
        finally:
            self.loops.pop()
        return {"kind": "while", "cond": cond, "invariants": invariants, "decreases": decreases,
                "doneWith": done_with, "body": body, "line": s.lineno}

    def unnarrow_assigned(self, body: list[ast.stmt]) -> None:
        """A loop body runs again after it changes a variable: a narrowing of that variable from
        before the loop does not hold at the top of later iterations (nor after the loop)."""
        for name in _assigned_names(body) | _mutated_names(body):
            self.drop_narrowing(name)

    def not_active_loop_var(self, name: str, node: ast.AST) -> None:
        if name in self.loop_vars:
            raise _err(f"'{name}' is already the variable of an enclosing loop; use a new name", node)

    def loop_counter(self, name: str, init: Raw, line: int) -> Raw:
        """Bind a desugared loop's counter (re-using a previous Raw IR declaration of it)."""
        prior = self.declared(name)
        visible = self.lookup(name)
        if self.is_ghost(name):
            raise UnsupportedError(f"ghost variable '{name}' cannot be a loop variable; use a new name", line)
        if visible is not None and visible != INT:
            raise UnsupportedError(f"loop variable '{name}' was a '{visible}'", line)
        self.frames[-1].names[name] = INT
        self.loop_expired.pop(name, None)
        if prior is not None or visible is not None:
            return {"kind": "assign", "target": name, "value": init, "line": line}
        self.frames[-1].declared[name] = INT
        self.taken.add(name)
        return {"kind": "let", "name": name, "mutable": True, **INT.typed(), "init": init, "line": line}

    def stable(self, node: ast.expr, body: list[ast.stmt], target: str) -> bool:
        """``node`` evaluates to the same value throughout the loop: a literal, or a name that
        neither the body nor the loop's own counter assignment changes."""
        if isinstance(node, ast.Constant) or (isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant)):
            return True
        if isinstance(node, ast.Name):
            return node.id != target and node.id not in _assigned_names(body)
        return False

    def bound_once(self, base: str, node: ast.expr, body: list[ast.stmt], line: int, out: list[Raw],
                   target: str) -> Raw:
        """Python evaluates `range(...)` bounds once; keep that by binding non-stable ones to a fresh local."""
        raw, ty = self.expr(node)
        self.need_int(ty, node, "range()")
        if self.stable(node, body, target):
            return raw
        name = self.fresh(base)
        self.frames[-1].declared[name] = INT
        out.append({"kind": "let", "name": name, "mutable": False, **INT.typed(), "init": raw, "line": line})
        return var(name)

    def for_(self, s: ast.For, boundary: int) -> list[Raw]:
        if s.orelse:
            raise _err("'for ... else' is not supported", s)
        self.unnarrow_assigned(s.body)
        it, tgt, line = s.iter, s.target, s.lineno
        out: list[Raw] = []
        callee = it.func.id if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and not it.keywords else None
        args = it.args if isinstance(it, ast.Call) else []
        if callee == "range":
            if not isinstance(tgt, ast.Name):
                raise _err("a range loop needs a single loop variable", s)
            if len(args) not in (1, 2):
                raise _err("only range(stop) and range(start, stop) are supported yet", s)
            i = tgt.id
            self.not_active_loop_var(i, s)
            start_node = args[0] if len(args) == 2 else ast.Constant(0, lineno=line, col_offset=0)
            stop_node = args[-1]
            start = self.bound_once(f"{i}_start", start_node, s.body, line, out, i)
            stop = self.bound_once(f"{i}_stop", stop_node, s.body, line, out, i)
            out.append(self.loop_counter(i, start, line))
            auto = binop("&&", binop("<=", start, var(i)), binop("||", binop("<=", var(i), stop), binop("===", var(i), start)))
            inc = {"kind": "assign", "target": i, "value": binop("+", var(i), num(1)), "line": line}
            counted = self.nonneg(start_node)  # the counter only grows from its start
            if counted:
                self.nonneg_counters.add(i)
            try:
                out.append(self.counted_loop(s, i, binop("<", var(i), stop), auto, inc, None, boundary))
            finally:
                self.nonneg_counters.discard(i)
            return out
        if callee == "enumerate":
            if not (isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2 and all(isinstance(e, ast.Name) for e in tgt.elts)):
                raise _err("enumerate loops are written 'for i, x in enumerate(xs)'", s)
            if len(args) != 1 or not isinstance(args[0], ast.Name):
                raise _err("enumerate(...) is supported over a list variable only", s)
            seq, sty = self.expr(args[0], share=False)
            if not sty.is_list:
                raise _err(f"enumerate needs a list, got '{sty}'", s)
            assert sty.elem is not None
            i, x = (e.id for e in tgt.elts if isinstance(e, ast.Name))
            self.not_active_loop_var(i, s)
            self.not_active_loop_var(x, s)
            self.not_reassigned(args[0].id, s.body)
            out.append(self.loop_counter(i, num(0), line))
            auto = binop("&&", binop("<=", num(0), var(i)), binop("<=", var(i), length(seq)))
            inc = {"kind": "assign", "target": i, "value": binop("+", var(i), num(1)), "line": line}
            elem = (x, sty.elem, {"kind": "index", "obj": seq, "idx": var(i)})
            self.iterating.append(args[0].id)
            self.iterated_vars.append(args[0].id)
            self.nonneg_counters.add(i)
            try:
                out.append(self.counted_loop(s, i, binop("<", var(i), length(seq)), auto, inc, elem, boundary))
            finally:
                self.iterating.pop()
                self.iterated_vars.pop()
                self.nonneg_counters.discard(i)
            return out
        if isinstance(tgt, ast.Tuple):
            raise _err("tuple loop targets are only supported with enumerate(...)", s)
        if not isinstance(tgt, ast.Name):
            raise _err("a for loop needs a single loop variable", s)
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id in ("reversed", "sorted", "zip"):
            raise _err(f"'{it.func.id}(...)' is not supported yet", s)
        seq, sty = self.expr(it, share=False)
        if not sty.is_list:
            raise _err(f"cannot iterate over '{sty}'", s)
        assert sty.elem is not None
        x = tgt.id
        self.not_active_loop_var(x, s)
        if self.lookup(x) is not None or self.declared(x) is not None:
            raise _err(f"the loop variable '{x}' is already bound; use a new name", s)
        # Python iterates the list object it got at loop entry.
        live = _live_names(it)
        if isinstance(it, ast.Name):
            self.not_reassigned(it.id, s.body)
        else:
            snap = self.fresh(f"{x}_iter")
            self.frames[-1].declared[snap] = sty
            out.append({"kind": "let", "name": snap, "mutable": False, **sty.typed(), "init": seq, "line": line})
            seq = var(snap)
        invariants, decreases, done_with = self.loop_specs(s)
        if decreases is not None:
            raise _err("a 'for x in xs' loop terminates on its own; '#@ decreases' is not used", s)
        self.push()
        self.frames[-1].names[x] = sty.elem
        self.frames[-1].declared[x] = sty.elem
        self.taken.add(x)
        self.loop_vars.add(x)
        if sty.elem.is_list:
            self.bindings.setdefault(x, []).append(_Binding(False, s, loop=True))
        self.loops.append(_Loop(None))
        self.iterating.extend(live)
        by_name = [it.id] if isinstance(it, ast.Name) else []
        self.iterated_vars.extend(by_name)
        try:
            body = self.body(s.body, line, boundary)
        finally:
            del self.iterating[len(self.iterating) - len(live):]
            del self.iterated_vars[len(self.iterated_vars) - len(by_name):]
            self.loops.pop()
            self.loop_vars.discard(x)
            self.pop(s.end_lineno or line)
        self.expired.pop(x, None)
        self.loop_expired[x] = s.end_lineno or line
        out.append({"kind": "forof", "names": [x], "iterable": seq, "invariants": invariants, "doneWith": done_with,
                    "body": body, "line": line})
        return out

    def counted_loop(self, s: ast.For, i: str, cond: Raw, auto: Raw, inc: Raw,
                     elem: tuple[str, PyType, Raw] | None, boundary: int) -> Raw:
        invariants, decreases, done_with = self.loop_specs(s)
        self.loop_vars.add(i)
        self.loops.append(_Loop(inc))
        self.push()
        pre: list[Raw] = []
        if elem is not None:
            x, xty, init = elem
            if self.lookup(x) is not None or self.declared(x) is not None:
                raise _err(f"the loop variable '{x}' is already bound; use a new name", s)
            self.frames[-1].names[x] = xty
            self.frames[-1].declared[x] = xty
            self.taken.add(x)
            self.loop_vars.add(x)
            if xty.is_list:
                self.bindings.setdefault(x, []).append(_Binding(False, s, loop=True))
            pre.append({"kind": "let", "name": x, "mutable": False, **xty.typed(), "init": init, "line": s.lineno})
        try:
            body = self.body(s.body, s.lineno, boundary)
        finally:
            self.loops.pop()
            if elem is not None:
                self.loop_vars.discard(elem[0])
            self.pop(s.end_lineno or s.lineno)
        end = s.end_lineno or s.lineno
        if elem is not None:
            self.expired.pop(elem[0], None)
            self.loop_expired[elem[0]] = end
        self.hide_loop_var(i, end)
        if decreases is None:
            # A counted loop's measure is implied by its bounds; Dafny infers it
            # from `i < stop` with `i` increasing.
            pass
        return {"kind": "while", "cond": cond, "invariants": [auto, *invariants], "decreases": decreases,
                "doneWith": done_with, "body": [*pre, *body, inc], "line": s.lineno}

    def not_reassigned(self, name: str, body: list[ast.stmt]) -> None:
        """A loop over the list `name` keeps iterating the original list if `name` is rebound;
        the model would re-read the variable, so rebinding it in the loop is rejected."""
        for st in body:
            for n in ast.walk(st):
                targets: list[ast.expr] = []
                if isinstance(n, ast.Assign):
                    targets = list(n.targets)
                elif isinstance(n, (ast.AnnAssign, ast.For)):
                    targets = [n.target]
                elif isinstance(n, ast.AugAssign) and not self._is_list_name(n.target):
                    targets = [n.target]
                if (any(isinstance(x, ast.Name) and x.id == name for t in targets for x in ast.walk(t))
                        or name in _pattern_names(n)):
                    raise _err(f"'{name}' is reassigned inside a loop over it (Python keeps iterating the "
                               "original list); use a new variable", n)

    def _is_list_name(self, t: ast.expr) -> bool:
        ty = self.lookup(t.id) if isinstance(t, ast.Name) else None
        return ty is not None and ty.is_list

    # ── expressions ──────────────────────────────────────────

    @staticmethod
    def assignable(got: PyType, want: PyType) -> bool:
        """A value of type ``got`` may be stored where ``want`` is expected: the same type, ``None``
        or a payload into an ``Optional`` (the engine wraps it), a narrowed union arm into its union."""
        got = got.widen()
        if got == want or ANY in (got, want):
            return True
        if want.kind == "optional":
            assert want.elem is not None
            return got == NONE or FunctionLowerer.assignable(got, want.elem)
        return False

    def expect(self, got: PyType, want: PyType | None, node: ast.AST, what: str) -> None:
        if want is not None and not self.assignable(got, want):
            raise _err(f"{what} a value of type '{got}', expected '{want}'", node)

    def check_type(self, got: PyType, want: PyType, a: Annotation, what: str) -> None:
        if not self.assignable(got, want):
            raise UnsupportedError(f"{what} a value of type '{got}', expected '{want}'", a.line, a.col)

    def cond(self, node: ast.expr) -> Raw:
        """A Python condition, as an explicit Raw IR bool (Python truthiness)."""
        if isinstance(node, ast.BoolOp):
            return self.bool_chain(node, self.cond)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.negated(node.operand)
        return self.truthy(self.expr(node, share=False), node)

    def bool_chain(self, node: ast.BoolOp, part: Any) -> Raw:
        """``a and b and c`` / ``a or b``: each operand is lowered where the earlier ones decided the
        chain goes on (true for `and`, false for `or`), so `x is not None and x > 0` narrows `x`."""
        is_and = isinstance(node.op, ast.And)
        facts: list[Fact] = []
        out: Raw | None = None
        for v in node.values:
            with self.assuming(facts):
                p = part(v)
            out = p if out is None else binop("&&" if is_and else "||", out, p)
            facts = facts + self.facts(v, is_and)
        assert out is not None
        return out

    def truthy(self, e: Typed, node: ast.AST) -> Raw:
        raw, ty = e
        if ty in (BOOL, ANY):
            return raw
        if ty == INT:
            return binop("!==", raw, num(0))
        if ty.is_list:
            return binop(">", length(raw), num(0))
        if ty.kind == "optional":
            assert ty.elem is not None
            if not self.types.always_truthy(ty.elem):
                raise _err(f"truthiness of '{ty}' also depends on the value (a falsy '{ty.elem}' is false too); "
                           "write 'x is not None'", node)
            return binop("!==", raw, dict(NONE_RAW))
        if self.types.always_truthy(ty):
            return {"kind": "bool", "value": True}
        raise _err(f"truthiness of '{ty}' is not supported", node)

    def negated(self, node: ast.expr) -> Raw:
        """``not node`` — Python's negated truthiness."""
        if not isinstance(node, (ast.BoolOp, ast.UnaryOp)):
            raw, ty = self.expr(node, share=False)
            if ty == INT:
                return binop("===", raw, num(0))
            if ty.is_list:
                return binop("===", length(raw), num(0))
            if ty in (BOOL, ANY):
                return unop("!", raw)
            if ty.kind == "optional":
                present = self.truthy((raw, ty), node)
                return binop("===", present["left"], present["right"])
            if self.types.always_truthy(ty):
                return {"kind": "bool", "value": False}
            raise _err(f"truthiness of '{ty}' is not supported", node)
        return unop("!", self.cond(node))

    def static_type(self, node: ast.expr) -> PyType | None:
        """The type of a simple expression without lowering it (or None)."""
        if isinstance(node, ast.Name):
            return self.lookup(node.id)
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            base = self.static_type(node.value)
            return base.elem if base is not None and base.is_list else None
        return None

    def expr(self, node: ast.expr, expected: PyType | None = None, share: bool = True) -> Typed:
        """Lower and type ``node``. ``share`` is False where a list value is only read
        (its identity cannot escape), which the aliasing check needs to know."""
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool):
                return {"kind": "bool", "value": v}, BOOL
            if isinstance(v, int):
                return num(v), INT
            if isinstance(v, float):
                raise _err("float literals are not supported: Python floats round", node)
            if v is None:
                return dict(NONE_RAW), NONE
            if isinstance(v, str):
                return self.string_literal(node, v, expected)
            raise _err(f"{type(v).__name__} literals are not supported yet", node)
        if isinstance(node, ast.Name):
            return self.name(node, share)
        if isinstance(node, ast.BinOp):
            return self.binop(node, expected)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return self.negated(node.operand), BOOL
            raw, ty = self.expr(node.operand)
            if isinstance(node.op, (ast.USub, ast.UAdd)):
                self.need_int(ty, node, "unary '-'" if isinstance(node.op, ast.USub) else "unary '+'")
                return (unop("-", raw) if isinstance(node.op, ast.USub) else raw), INT
            raise _err("'~' is not supported yet", node)
        if isinstance(node, ast.BoolOp):
            word = "and" if isinstance(node.op, ast.And) else "or"

            def operand(v: ast.expr) -> Raw:
                raw, t = self.expr(v, share=False)
                if t not in (BOOL, ANY):
                    raise _err(f"'{word}' on non-bool operands in a value position returns an operand, "
                               f"not a bool; compare explicitly (e.g. 'x != 0')", node)
                return raw
            return self.bool_chain(node, operand), BOOL
        if isinstance(node, ast.Compare):
            return self.compare(node), BOOL
        if isinstance(node, ast.IfExp):
            cond = self.cond(node.test)
            with self.assuming(self.facts(node.test, True)):
                a, ta = self.expr(node.body, expected, share)
            with self.assuming(self.facts(node.test, False)):
                b, tb = self.expr(node.orelse, expected if ta == ANY or ta == NONE else ta.widen(), share)
            ta, tb = ta.widen(), tb.widen()
            if expected is not None and expected.kind == "optional" and NONE in (ta, tb):
                self.expect(ta, expected, node.body, "the conditional expression's first branch is")
                self.expect(tb, expected, node.orelse, "the conditional expression's second branch is")
                return {"kind": "conditional", "cond": cond, "then": a, "else": b}, expected
            if ta != tb and ANY not in (ta, tb):
                raise _err(f"conditional expression branches have different types '{ta}' and '{tb}'", node)
            return {"kind": "conditional", "cond": cond, "then": a, "else": b}, (ta if ta != ANY else tb)
        if isinstance(node, ast.Call):
            return self.call(node, expected, share)
        if isinstance(node, ast.List):
            return self.list_literal(node, expected)
        if isinstance(node, ast.Subscript):
            return self.subscript(node)
        if isinstance(node, ast.ListComp):
            return self.list_comp(node)
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Tuple):
            return self.tuple_literal(node, expected)
        if isinstance(node, ast.Dict) and expected is not None and expected.kind == "record":
            return self.typeddict_literal(node, expected)
        if isinstance(node, (ast.Dict, ast.Set, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                             ast.JoinedStr, ast.Lambda, ast.Starred)):
            raise _err(f"'{ast.unparse(node)}' is not supported yet", node)
        raise _err(f"'{ast.unparse(node)}' is not supported", node)

    def name(self, node: ast.Name, share: bool = True) -> Typed:
        n = node.id
        ty = self.lookup(n)
        if ty is not None:
            if self.is_ghost(n) and not self.in_spec:
                raise _err(f"ghost variable '{n}' cannot be used in code", node)
            if ty.is_list and not self.in_spec:
                self.uses.setdefault(n, []).append(_Use(share, node))
            nt = self.narrowing((n,))
            if nt is not None and nt.kind != "variant":
                ty = nt  # `x` after `x is not None`: the payload
            return var(self.ir_name(n)), ty
        if self.in_spec and n == "result":
            if not self.allow_result:
                raise _err("'result' is only valid in '#@ ensures'", node)
            nt = self.narrowing(("result",))
            return {"kind": "result"}, (nt if nt is not None and nt.kind != "variant" else self.sig.returns)
        if self.types.get(n) is not None:
            raise _err(f"'{n}' is a type; it is only usable in annotations, constructor calls, isinstance and "
                       "patterns", node)
        if n in self.loop_expired:
            raise _err(f"'{n}' is not available after its loop (Python leaves it at the last element, "
                       f"or unbound if the loop never ran); keep the value you need in another variable", node)
        if n in self.expired:
            raise _err(f"'{n}' is used outside the block that first assigns it; "
                       f"bind it (e.g. '{n}: int = 0') before that block", node)
        if n in ("True", "False", "None"):
            raise _err(f"'{n}' is not supported here", node)
        raise _err(f"unknown name '{n}'", node)

    def need_int(self, ty: PyType, node: ast.AST, what: str) -> None:
        if ty == BOOL:
            raise _err(f"arithmetic on 'bool' is not supported ({what})", node)
        if ty not in (INT, ANY):
            raise _err(f"{what} needs 'int', got '{ty}'", node)

    def arith(self, op: ast.operator, left: Typed, right: Typed, node: ast.AST) -> Typed:
        if isinstance(op, ast.Div):
            raise _err("'/' produces a float; use '//' for integer division", node)
        sym = _ARITH.get(type(op))
        if sym is None:
            raise _err(f"operator '{type(op).__name__}' is not supported yet", node)
        self.need_int(left[1], node, f"'{sym}'")
        self.need_int(right[1], node, f"'{sym}'")
        return binop(sym, left[0], right[0]), INT

    def binop(self, node: ast.BinOp, expected: PyType | None = None) -> Typed:
        if isinstance(node.op, ast.Pow):
            base, bty = self.expr(node.left)
            self.need_int(bty, node, "'**'")
            k = node.right
            if not (isinstance(k, ast.Constant) and type(k.value) is int and 0 <= k.value <= 4):
                raise _err("'**' needs a literal exponent between 0 and 4", node)
            if k.value == 0:
                return num(1), INT
            out = base
            for _ in range(k.value - 1):
                out = binop("*", out, base)
            return out, INT
        if isinstance(node.op, ast.Div):
            raise _err("'/' produces a float; use '//' for integer division", node)
        if type(node.op) not in _ARITH:
            raise _err(f"operator in '{ast.unparse(node)}' is not supported yet", node)
        want = expected if expected is not None and expected.is_list else None
        left = self.expr(node.left, want, share=False)
        right = self.expr(node.right, want or (left[1] if left[1].is_list else None), share=False)
        if left[1].is_list or right[1].is_list:
            if not isinstance(node.op, ast.Add):
                raise _err(f"'{ast.unparse(node)}' is not supported on lists", node)
            if left[1] != right[1]:
                raise _err(f"cannot concatenate '{left[1]}' and '{right[1]}'", node)
            return binop("arrayConcat", left[0], right[0]), left[1]
        return self.arith(node.op, left, right, node)

    def compare(self, node: ast.Compare) -> Raw:
        operands = [node.left, *node.comparators]
        for mid in operands[1:-1]:
            if not self.is_simple(mid):
                raise _err("the middle of a chained comparison cannot contain a call "
                           "(Python evaluates it once); bind it to a variable first", node)
        out: Raw | None = None
        lowered: list[Typed | None] = [None] * len(operands)

        def lower(k: int, expected: PyType | None = None) -> Typed:
            got = lowered[k]
            if got is None:
                got = lowered[k] = self.expr(operands[k], expected, share=False)
            return got

        for i, op in enumerate(node.ops):
            a, b = operands[i], operands[i + 1]
            src = _CMP_SRC.get(type(op), "is" if isinstance(op, ast.Is) else "is not"
                               if isinstance(op, ast.IsNot) else "in")
            if isinstance(op, (ast.Is, ast.IsNot)):
                c = self.identity(a, b, op, node)
            elif isinstance(op, (ast.In, ast.NotIn)):
                if _is_str(a) and lowered[i] is None:
                    _, rt0 = lower(i + 1)
                    lower(i, rt0.elem if rt0.is_list else None)
                l, lt = lower(i)
                if isinstance(b, ast.List) and lt.widen().kind in ("enum", "literal"):
                    # A literal list of enum members has no element type the engine could read off
                    # `includes`; spell out Python's element-wise `==` instead.
                    c = self.in_literal_list(a, l, lt.widen(), b, node)
                    c = unop("!", c) if isinstance(op, ast.NotIn) else c
                    out = c if out is None else binop("&&", out, c)
                    continue
                r, rt = lower(i + 1, list_of(lt) if lt not in (ANY, NONE) else None)
                if not rt.is_list and rt != ANY:
                    raise _err(f"'in' needs a list on the right, got '{rt}'", node)
                lt = lt.widen()
                if rt.is_list and lt != rt.elem and lt != ANY:
                    raise _err(f"'in' between '{lt}' and '{rt}'", node)
                c = method(r, "includes", l)
                c = unop("!", c) if isinstance(op, ast.NotIn) else c
            elif src in ("==", "!=") and (_is_none(a) or _is_none(b)):
                raise _err(f"'{src} None' is not supported; write '{'is' if src == '==' else 'is not'} None'", node)
            elif src in ("==", "!=") and (isinstance(a, ast.Tuple) or isinstance(b, ast.Tuple)):
                c = self.tuple_equality(i, operands, lower, src, node)
            else:
                if _is_str(a) and lowered[i] is None:
                    r, rt = lower(i + 1)
                    l, lt = lower(i, rt)
                else:
                    l, lt = lower(i)
                    r, rt = lower(i + 1, lt.widen() if lt not in (ANY, NONE) else None)
                lt, rt = lt.widen(), rt.widen()
                if lt.is_list and rt.is_list and lt != rt:
                    # An empty literal adapts to the other side's element type.
                    raise _err(f"'{src}' between '{lt}' and '{rt}' is not supported", node)
                if not self.comparable(lt, rt):
                    raise _err(f"'{src}' between '{lt}' and '{rt}' is not supported "
                               f"(bool is an int subclass in Python; compare like types)", node)
                if src in ("<", "<=", ">", ">="):
                    if BOOL in (lt, rt):
                        raise _err(f"'{src}' on 'bool' is not supported", node)
                    if lt not in (INT, ANY) or rt not in (INT, ANY):
                        raise _err(f"'{src}' on '{lt if lt not in (INT, ANY) else rt}' is not supported", node)
                c = binop(_CMP[type(op)], l, r)
            out = c if out is None else binop("&&", out, c)
        assert out is not None
        return out

    def in_literal_list(self, a: ast.expr, l: Raw, lt: PyType, b: ast.List, node: ast.Compare) -> Raw:
        if not b.elts:
            return {"kind": "bool", "value": False}
        if not self.is_simple(a) or not all(self.is_simple(e) for e in b.elts):
            raise _err("'in' on a literal list of enum values: bind the operands to variables first", node)
        parts = []
        for e in b.elts:
            r, rt = self.expr(e, lt, share=False)
            if rt.widen() != lt:
                raise _err(f"'in' between '{lt}' and a list holding '{rt}'", e)
            parts.append(binop("===", copy.deepcopy(l), r))
        out = parts[0]
        for p in parts[1:]:
            out = binop("||", out, p)
        return out

    @staticmethod
    def comparable(lt: PyType, rt: PyType) -> bool:
        """``==`` between the two types is the model's equality: the same type, or an optional
        and its payload (Python: `None == 3` is False, as the engine's optional comparison)."""
        if lt == rt or ANY in (lt, rt):
            return True
        return (lt.kind == "optional" and lt.elem == rt) or (rt.kind == "optional" and rt.elem == lt)

    def identity(self, a: ast.expr, b: ast.expr, op: ast.cmpop, node: ast.Compare) -> Raw:
        """``x is None`` / ``x is not None`` (strict against the `undefined` sentinel), and ``is``
        between members of one enum (members are singletons: identity is equality)."""
        sym = "===" if isinstance(op, ast.Is) else "!=="
        if _is_none(a) or _is_none(b):
            other = b if _is_none(a) else a
            if _is_none(other):
                raise _err("'None is None' is not supported", node)
            raw, _ = self.expr(other, share=False)
            ty = self.storage_type(other)
            if ty is None or ty.kind != "optional":
                raise _err(f"'{ast.unparse(node)}': '{ast.unparse(other)}' is a '{ty}', which is never None",
                           node)
            return binop(sym, raw, dict(NONE_RAW)) if other is a else binop(sym, dict(NONE_RAW), raw)
        l, lt = self.expr(a, share=False)
        r, rt = self.expr(b, share=False)
        if lt.kind == "enum" and lt == rt:
            return binop(sym, l, r)
        raise _err("'is' is only supported against None (and between members of one enum)", node)

    def storage_type(self, node: ast.expr) -> PyType | None:
        """The declared type of ``node`` (an access path keeps its optional type even where it is narrowed)."""
        p = self.path_of(node)
        if p is None:
            return self.expr(node, share=False)[1]
        if isinstance(node, ast.Name):
            return self.lookup(node.id) if p != ("result",) else self.sig.returns
        assert isinstance(node, (ast.Attribute, ast.Subscript))
        bt = self.path_type(node.value)
        decl = self.record_decl(bt) if bt is not None else None
        return decl.field_type(p[-1]) if decl is not None else None

    def tuple_equality(self, i: int, operands: list[ast.expr], lower: Any, src: str, node: ast.Compare) -> Raw:
        """``t == (a, b)``: Python compares tuples element by element; a literal has no tuple type
        of its own in Raw IR, so the comparison is spelled out per slot."""
        sides: list[list[Typed]] = []
        for k in (i, i + 1):
            e = operands[k]
            if isinstance(e, ast.Tuple):
                sides.append([self.expr(x, share=False) for x in e.elts])
                continue
            raw, ty = lower(k)
            if ty.kind != "tuple":
                raise _err(f"'{src}' between '{ty}' and a tuple is not supported", node)
            if has_call(raw):
                raise _err("compare a tuple with a literal only through a variable (it is read once per "
                           "element); bind it first", node)
            sides.append([({"kind": "index", "obj": raw, "idx": num(j)}, t) for j, t in enumerate(ty.elems)])
        left, right = sides
        if len(left) != len(right):
            raise _err(f"'{src}' between tuples of different lengths is always "
                       f"{'False' if src == '==' else 'True'}; not supported", node)
        parts = []
        for (l, lt), (r, rt) in zip(left, right):
            if lt.kind == "tuple" or rt.kind == "tuple":
                raise _err("nested tuples in a tuple comparison are not supported", node)
            if not self.comparable(lt.widen(), rt.widen()):
                raise _err(f"'{src}' between '{lt}' and '{rt}' is not supported", node)
            parts.append(binop("===", l, r))
        eq = conj(parts)
        return eq if src == "==" else unop("!", eq)

    @staticmethod
    def is_simple(node: ast.expr) -> bool:
        """Safe to evaluate twice: subset expressions have no side effects, so only
        calls (which the engine may lift into separate statements) are excluded."""
        return not any(isinstance(n, ast.Call) for n in ast.walk(node))

    # ── records, enums, literals, tuples ─────────────────────

    def string_literal(self, node: ast.expr, v: str, expected: PyType | None) -> Typed:
        """A string is a value of a ``Literal`` type (a constructor of its string union) where one is expected."""
        want = expected.elem if expected is not None and expected.kind == "optional" else expected
        if want is not None and want.kind == "literal":
            t = self.types.get(want.name)
            assert t is not None
            if v not in t.members:
                raise _err(f"{v!r} is not a value of '{want}' ({', '.join(map(repr, t.members))})", node)
            return string(v), want
        raise _err("string values are supported only where a Literal type is expected "
                   "(str itself is planned for M4)", node)

    def attribute(self, node: ast.Attribute) -> Typed:
        base = node.value
        if isinstance(base, ast.Name) and self.lookup(base.id) is None:
            t = self.types.get(base.id)
            if t is not None and t.kind == "enum":
                if node.attr not in t.members:
                    raise _err(f"'{t.name}' has no member '{node.attr}'", node)
                # A member is the constructor of the enum's string union (the engine coerces it by type).
                return string(node.attr), t.pytype
        obj, oty = self.expr(base, share=False)
        if oty.kind == "enum" and node.attr in ("value", "name"):
            raise _err(f"'.{node.attr}' of an enum member is not supported yet; compare members directly", node)
        if oty.kind == "record":
            decl = self.types.get(oty.name)
            assert decl is not None
            if decl.style == "typeddict":
                raise _err(f"a TypedDict has no attributes; read the key with ['{node.attr}']", node)
            return self.field_read(obj, decl, node.attr, node)
        if oty.kind == "union":
            return self.field_read(obj, self.narrowed_arm(base, oty, node.attr, node), node.attr, node)
        raise _err(f"attribute '.{node.attr}' of '{oty}' is not supported", node)

    def narrowed_arm(self, base: ast.expr, uty: PyType, fname: str, node: ast.AST) -> UserType:
        p = self.path_of(base)
        nt = self.narrowing(p) if p is not None else None
        if nt is None or nt.kind != "variant":
            u = self.types.get(uty.name)
            assert u is not None
            raise _err(f"'{ast.unparse(base)}' is a '{uty}' (one of {', '.join(u.variants)}); narrow it with "
                       f"isinstance or match before reading '{fname}'", node)
        decl = self.types.get(nt.name)
        assert decl is not None
        return decl

    def field_read(self, obj: Raw, decl: UserType, fname: str, node: ast.expr) -> Typed:
        fty = decl.field_type(fname)
        if fty is None:
            raise _err(f"'{decl.name}' has no field '{fname}'", node)
        p = self.path_of(node)
        nt = self.narrowing(p) if p is not None else None
        if nt is not None and nt.kind != "variant":
            fty = nt
        return field_(obj, fname), fty

    def typeddict_read(self, obj: Raw, oty: PyType, node: ast.Subscript) -> Typed:
        decl = self.types.get(oty.name)
        assert decl is not None
        key = node.slice
        if decl.style != "typeddict" or not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            what = {"namedtuple": "a NamedTuple is read by field name (indexing is not supported yet)",
                    "dataclass": "a dataclass is read by field name"}.get(decl.style, f"indexing '{oty}'")
            raise _err(f"'{ast.unparse(node)}': {what}", node)
        return self.field_read(obj, decl, key.value, node)

    def tuple_index(self, seq: Raw, sty: PyType, node: ast.Subscript) -> Typed:
        k_node = node.slice
        k: int | None = None
        if isinstance(k_node, ast.Constant) and type(k_node.value) is int:
            k = k_node.value
        elif (isinstance(k_node, ast.UnaryOp) and isinstance(k_node.op, ast.USub)
              and isinstance(k_node.operand, ast.Constant) and type(k_node.operand.value) is int):
            k = -k_node.operand.value
        if k is None:
            raise _err("a tuple index must be an integer literal (each slot has its own type)", node)
        n = len(sty.elems)
        if not -n <= k < n:
            raise _err(f"tuple index {k} is out of range for '{sty}' (Python raises IndexError)", node)
        k = k % n
        return {"kind": "index", "obj": seq, "idx": num(k)}, sty.elems[k]

    def tuple_literal(self, node: ast.Tuple, expected: PyType | None) -> Typed:
        if len(node.elts) < 2:
            raise _err("tuples need at least two elements", node)
        slots = expected.elems if (expected is not None and expected.kind == "tuple"
                                   and len(expected.elems) == len(node.elts)) else None
        elems: list[Raw] = []
        tys: list[PyType] = []
        for i, e in enumerate(node.elts):
            if isinstance(e, ast.Starred):
                raise _err("'*' unpacking in tuple literals is not supported", e)
            slot = slots[i] if slots is not None else None
            # Stored in the tuple: a list element is shared with it.
            raw, t = self.expr(e, slot)
            if slot is not None:
                self.expect(t, slot, e, f"slot {i} of '{expected}' gets")
                t = slot
            elif t in (NONE, ANY):
                raise _err("cannot infer the type of this tuple; annotate the variable", e)
            elems.append(raw)
            tys.append(t.widen())
        return {"kind": "arrayLiteral", "elems": elems}, tuple_of(*tys)

    def typeddict_literal(self, node: ast.Dict, expected: PyType) -> Typed:
        decl = self.types.get(expected.name)
        assert decl is not None
        if decl.style != "typeddict":
            raise _err(f"a dict literal is not a '{expected}' (only a TypedDict is built from one)", node)
        given: dict[str, ast.expr] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                raise _err("'**' in a TypedDict literal is not supported", v)
            if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                raise _err("TypedDict keys must be string literals", k)
            if k.value in given:
                raise _err(f"key {k.value!r} is given twice", k)
            given[k.value] = v
        return self.record_value(decl, given, node)

    def record_value(self, decl: UserType, given: dict[str, ast.expr], node: ast.expr) -> Typed:
        fields = [f for f, _ in decl.fields]
        extra = [f for f in given if f not in fields]
        if extra:
            raise _err(f"'{decl.name}' has no field '{extra[0]}'", given[extra[0]])
        missing = [f for f in fields if f not in given]
        if missing:
            raise _err(f"'{decl.name}' needs every field; missing {', '.join(repr(m) for m in missing)}", node)
        values: list[Raw] = []
        for f, fty in decl.fields:
            # Stored in the record: a list passed in is shared with it (no later in-place change).
            raw, t = self.expr(given[f], fty)
            self.expect(t, fty, given[f], f"field '{f}' of '{decl.name}' gets")
            values.append({"name": f, "value": raw})
        rty = decl.pytype
        if decl.union is not None:
            values.insert(0, {"name": TypeTable.DISCRIMINANT, "value": string(decl.name)})
            rty = PyType("union", name=decl.union)
        return {"kind": "record", "spread": None, "fields": values, **_asserted(rty)}, rty

    def construct(self, decl: UserType, node: ast.Call) -> Typed:
        """``P(a, b)`` / ``P(f=a, g=b)``: a record literal (a union arm's carries its class as the tag)."""
        if decl.style == "typeddict" and node.args:
            raise _err(f"a TypedDict is built from keyword arguments ('{decl.name}(key=...)')", node)
        fields = [f for f, _ in decl.fields]
        if len(node.args) > len(fields):
            raise _err(f"'{decl.name}' takes {len(fields)} field(s), got {len(node.args)} positional argument(s)",
                       node)
        given: dict[str, ast.expr] = {}
        for f, a in zip(fields, node.args):
            if isinstance(a, ast.Starred):
                raise _err("'*' arguments are not supported", a)
            given[f] = a
        for kw in node.keywords:
            if kw.arg is None:
                raise _err("'**' arguments are not supported", kw.value)
            if kw.arg in given:
                raise _err(f"field '{kw.arg}' of '{decl.name}' is given twice", kw.value)
            given[kw.arg] = kw.value
        return self.record_value(decl, given, node)

    def replace(self, node: ast.Call) -> Typed:
        """``dataclasses.replace(p, f=v)``: a copy of the frozen dataclass ``p`` with fields changed."""
        if len(node.args) != 1 or not node.keywords:
            raise _err("dataclasses.replace is written 'replace(p, field=value, ...)'", node)
        obj, oty = self.expr(node.args[0], share=False)
        decl = self.types.get(oty.name) if oty.kind == "record" else None
        if decl is None or decl.style != "dataclass":
            raise _err(f"dataclasses.replace needs a frozen dataclass, got '{oty}'", node)
        values: list[Raw] = []
        seen: set[str] = set()
        for kw in node.keywords:
            if kw.arg is None:
                raise _err("'**' arguments are not supported", kw.value)
            fty = decl.field_type(kw.arg)
            if fty is None:
                raise _err(f"'{decl.name}' has no field '{kw.arg}'", kw.value)
            if kw.arg in seen:
                raise _err(f"field '{kw.arg}' is given twice", kw.value)
            seen.add(kw.arg)
            raw, t = self.expr(kw.value, fty)
            self.expect(t, fty, kw.value, f"field '{kw.arg}' of '{decl.name}' gets")
            values.append({"name": kw.arg, "value": raw})
        return {"kind": "record", "spread": _clone(obj), "fields": values, **_asserted(oty)}, oty

    def isinstance_(self, node: ast.Call) -> Typed:
        """``isinstance(u, C)`` on a union of dataclasses: a test of the (synthetic) class tag."""
        if len(node.args) != 2 or node.keywords:
            raise _err("isinstance takes a value and a class", node)
        cls = node.args[1]
        if not isinstance(cls, ast.Name):
            raise _err("isinstance is supported with a single class (not a tuple of classes)", cls)
        obj, oty = self.expr(node.args[0], share=False)
        oty = oty.widen()
        if oty.kind != "union":
            raise _err(f"isinstance is supported on a union of dataclasses, got '{oty}'", node)
        u = self.types.get(oty.name)
        assert u is not None
        if cls.id not in u.variants:
            raise _err(f"'{cls.id}' is not an arm of '{u.name}' ({', '.join(u.variants)})", cls)
        return binop("===", field_(obj, TypeTable.DISCRIMINANT), string(cls.id)), BOOL

    # ── lists ────────────────────────────────────────────────

    def list_literal(self, node: ast.List, expected: PyType | None) -> Typed:
        want = expected.elem if expected is not None and expected.is_list else None
        elems: list[Raw] = []
        ety = want
        for e in node.elts:
            if isinstance(e, ast.Starred):
                raise _err("'*' unpacking in list literals is not supported yet", e)
            raw, t = self.expr(e, ety)
            if ety is not None and t != ety and ANY not in (t, ety):
                raise _err(f"list elements of types '{ety}' and '{t}' (lists hold one type)", e)
            ety = ety if ety is not None and ety != ANY else t
            elems.append(raw)
        if ety is None:
            raise _err("cannot infer the element type of '[]'; annotate the variable (e.g. 'ys: list[int] = []')", node)
        return {"kind": "arrayLiteral", "elems": elems}, list_of(ety)

    def index_expr(self, seq: Raw, idx_node: ast.expr) -> Raw:
        """A list index, read as Python does: ``-len(xs) <= i < len(xs)``, a negative index counting
        from the end. A negative literal becomes ``len - k``; an index that may be negative becomes
        ``i if i >= 0 else len + i``, so the verifier proves exactly Python's range. An index known
        to be non-negative (a literal, ``len``, a ``nat``, a counter from a non-negative start)
        stays as it is. In specs the index must be proven non-negative (Dafny checks it)."""
        if (isinstance(idx_node, ast.UnaryOp) and isinstance(idx_node.op, ast.USub)
                and isinstance(idx_node.operand, ast.Constant) and type(idx_node.operand.value) is int):
            k = idx_node.operand.value
            return num(0) if k == 0 else binop("-", length(seq), num(k))
        raw, ty = self.expr(idx_node)
        self.need_int(ty, idx_node, "a list index")
        if self.in_spec or self.nonneg(idx_node):
            return raw
        if has_call(raw) or has_call(seq):
            raise _err("an index that may be negative is read twice (Python counts it from the end); "
                       "bind the list and the index to variables first", idx_node)
        return {"kind": "conditional", "cond": binop(">=", raw, num(0)), "then": raw,
                "else": binop("+", length(seq), copy.deepcopy(raw))}

    def nonneg(self, node: ast.expr) -> bool:
        """``node`` is syntactically known to be ``>= 0``."""
        if isinstance(node, ast.Constant):
            return type(node.value) is int and node.value >= 0
        if isinstance(node, ast.Name):
            return node.id in self.nonneg_counters or node.id in self.nat_names
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len"
                and node.func.id not in self.local_names):
            return True
        if isinstance(node, ast.BinOp):
            positive_literal = (isinstance(node.right, ast.Constant) and type(node.right.value) is int
                                and node.right.value > 0)
            if isinstance(node.op, (ast.Add, ast.Mult)):
                return self.nonneg(node.left) and self.nonneg(node.right)
            if isinstance(node.op, ast.FloorDiv):
                return self.nonneg(node.left) and positive_literal
            if isinstance(node.op, ast.Mod):
                return positive_literal  # floored modulo takes the divisor's sign
        return False

    def subscript(self, node: ast.Subscript) -> Typed:
        seq, sty = self.expr(node.value, share=False)
        if sty.kind == "tuple":
            return self.tuple_index(seq, sty, node)
        if sty.kind in ("record", "union"):
            return self.typeddict_read(seq, sty, node)
        if not sty.is_list:
            raise _err(f"indexing '{sty}' is not supported yet", node)
        assert sty.elem is not None
        if isinstance(node.slice, ast.Slice):
            sl = node.slice
            if sl.step is not None:
                raise _err("slices with a step are not supported", node)
            lo = self.slice_bound(sl.lower, num(0))
            hi = self.slice_bound(sl.upper, length(seq))
            # The file enables `safe-slice`: Python's clamping, negative-from-the-end slices.
            return method(seq, "slice", lo, hi), sty
        return {"kind": "index", "obj": seq, "idx": self.index_expr(seq, node.slice)}, sty.elem

    def slice_bound(self, node: ast.expr | None, default: Raw) -> Raw:
        if node is None:
            return default
        raw, ty = self.expr(node)
        self.need_int(ty, node, "a slice bound")
        return raw

    def comprehension(self, node: ast.ListComp | ast.GeneratorExp) -> tuple[ast.comprehension, str]:
        if len(node.generators) != 1:
            raise _err("comprehensions with one 'for' clause only are supported", node)
        gen = node.generators[0]
        if gen.is_async:
            raise _err("async comprehensions are not supported", node)
        if not isinstance(gen.target, ast.Name):
            raise _err("a comprehension needs a single loop variable", node)
        x = gen.target.id
        if self.lookup(x) is not None:
            raise _err(f"comprehension variable '{x}' shadows an existing name; use a new name", node)
        return gen, x

    def lambda_(self, x: str, ir_x: str, xty: PyType, body: ast.expr, as_cond: bool) -> Typed:
        self.push()
        self.frames[-1].names[x] = xty
        self.frames[-1].declared[x] = xty
        if ir_x != x:
            self.frames[-1].renames[x] = ir_x
        try:
            if as_cond:
                raw, ty = self.cond(body), BOOL
            else:
                raw, ty = self.expr(body)
        finally:
            self.frames.pop()
        # A spec-only pass-through call (a ghost function from the .dfy) has no
        # known type: leave the type out and let the engine infer it.
        param: Raw = {"name": ir_x, **(xty.typed() if xty.known else {})}
        lam: Raw = {"kind": "lambda", "params": [param], "body": raw}
        if ty.known:
            lam["returnTsType"], lam["returnTy"] = ty.raw, ty.ty
        return lam, ty

    def iter_source(self, gen: ast.comprehension, node: ast.AST) -> Typed:
        it = gen.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
            raise _err("'range' outside a 'for' loop is only supported in specs", node)
        seq, sty = self.expr(it, share=False)
        if not sty.is_list:
            raise _err(f"cannot iterate over '{sty}'", node)
        return seq, sty

    def guard(self, gen: ast.comprehension) -> ast.expr | None:
        if not gen.ifs:
            return None
        if len(gen.ifs) == 1:
            return gen.ifs[0]
        return ast.BoolOp(ast.And(), list(gen.ifs), lineno=gen.ifs[0].lineno, col_offset=gen.ifs[0].col_offset)

    def list_comp(self, node: ast.ListComp) -> Typed:
        gen, x = self.comprehension(node)
        seq, sty = self.iter_source(gen, node)
        assert sty.elem is not None
        ir_x = self.binder(x, [gen.iter])
        cond = self.guard(gen)
        out = seq
        if cond is not None:
            lam, _ = self.lambda_(x, ir_x, sty.elem, cond, as_cond=True)
            out = method(out, "filter", lam)
        if isinstance(node.elt, ast.Name) and node.elt.id == x:
            # `[x for x in xs]` builds a new list equal to xs: a clone, as `list(xs)`
            # (with a guard it is a `filter` call, already a fresh value).
            return (_clone(out) if cond is None else out), sty
        lam, ety = self.lambda_(x, ir_x, sty.elem, node.elt, as_cond=False)
        return method(out, "map", lam), list_of(ety)

    def all_any(self, name: str, node: ast.Call) -> Typed:
        if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
            raise _err(f"{name}() is supported over a generator, e.g. {name}(p(x) for x in xs)", node)
        g = node.args[0]
        gen, x = self.comprehension(g)
        cond = self.guard(gen)
        it = gen.iter
        is_range = isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
        ir_x = self.binder(x, [it])
        if self.in_spec:
            # Specs: a bounded quantifier, the form the prover reasons with best.
            self.push()
            try:
                if is_range:
                    assert isinstance(it, ast.Call)
                    if it.keywords or len(it.args) not in (1, 2):
                        raise _err("only range(stop) and range(start, stop) are supported yet", node)
                    lo = self.expr(it.args[0])[0] if len(it.args) == 2 else num(0)
                    hi = self.expr(it.args[-1])[0]
                    xty, vt = INT, "int"
                    domain = [binop("<=", lo, var(ir_x)), binop("<", var(ir_x), hi)]
                else:
                    seq, sty = self.expr(it, share=False)
                    if not sty.is_list:
                        raise _err(f"cannot iterate over '{sty}'", node)
                    assert sty.elem is not None
                    if not sty.elem.known:
                        raise _err("cannot infer the element type to quantify over; annotate it", node)
                    if sty.elem.has_tuple:
                        raise _err("quantifying over tuples is not supported", node)
                    xty, vt = sty.elem, sty.elem.raw
                    domain = [method(seq, "includes", var(ir_x))]
                self.frames[-1].names[x] = xty
                if ir_x != x:
                    self.frames[-1].renames[x] = ir_x
                if cond is not None:
                    domain.append(self.cond(cond))
                body = self.cond(g.elt)
            finally:
                self.frames.pop()
            if name == "all":
                return {"kind": "forall", "var": ir_x, "varType": vt, "body": binop("==>", conj(domain), body)}, BOOL
            return {"kind": "exists", "var": ir_x, "varType": vt, "body": conj([*domain, body])}, BOOL
        seq, sty = self.iter_source(gen, node)
        assert sty.elem is not None
        pred: ast.expr
        if cond is not None:
            pred = (ast.BoolOp(ast.Or(), [ast.UnaryOp(ast.Not(), cond), g.elt]) if name == "all"
                    else ast.BoolOp(ast.And(), [cond, g.elt]))
            ast.copy_location(pred, g.elt)
            ast.fix_missing_locations(pred)
        else:
            pred = g.elt
        lam, _ = self.lambda_(x, ir_x, sty.elem, pred, as_cond=True)
        return method(seq, "every" if name == "all" else "some", lam), BOOL

    # ── calls ────────────────────────────────────────────────

    def call(self, node: ast.Call, expected: PyType | None = None, share: bool = True) -> Typed:
        if self.in_spec and isinstance(node.func, ast.Name) and node.func.id in ("forall", "exists"):
            return self.quantifier(node.func.id, node)
        f = node.func
        if isinstance(f, ast.Name) and f.id not in self.local_names and self.lookup(f.id) is None:
            ut = self.types.get(f.id)
            if ut is not None:
                if ut.kind == "enum":
                    raise _err(f"'{f.id}(...)' is not supported; use a member, e.g. '{f.id}.{ut.members[0]}'", node)
                if ut.kind != "record":
                    raise _err(f"'{f.id}(...)' is not supported; '{f.id}' is a type alias", node)
                return self.construct(ut, node)
            if f.id == "replace" and "replace" in self.imported:
                return self.replace(node)
            if f.id == "isinstance":
                return self.isinstance_(node)
        if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "dataclasses"
                and "dataclasses" in self.imported and self.lookup("dataclasses") is None):
            if f.attr == "replace":
                return self.replace(node)
            raise _err(f"'dataclasses.{f.attr}' is not supported", node)
        if isinstance(f, ast.Attribute) and f.attr == "pop":
            rty = self.static_type(f.value)
            if rty is not None and rty.is_list:
                # `bind` and `expr_stmt` lower the two supported forms before getting here.
                raise _err("'pop()' is supported only as 'x = xs.pop()' or as a statement 'xs.pop()'", node)
        if node.keywords:
            raise _err("keyword arguments are not supported", node)
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise _err("'*' arguments are not supported", node)
        if isinstance(node.func, ast.Attribute):
            rty = self.static_type(node.func.value)
            meth = node.func.attr
            if rty is not None and rty.is_list and (meth in UNSUPPORTED_LIST_METHODS or meth in MUTATING_METHODS):
                if meth in MUTATING_METHODS:
                    raise _err(f"'{meth}' changes the list and returns None; call it as a statement", node)
                raise _err(f"'{meth}' is not supported yet", node)
            raise _err(f"method call '{ast.unparse(node)}' is not supported here", node)
        if not isinstance(node.func, ast.Name):
            raise _err(f"call '{ast.unparse(node)}' is not supported yet", node)
        name = node.func.id
        if self.lookup(name) is not None or name in self.local_names:
            raise _err(f"'{name}' is a local variable of '{self.sig.name}' (Python makes every name assigned in a "
                       f"function local to all of it), so '{name}(...)' does not call a function", node)
        if name in self.functions:
            return self.user_call(self.functions[name], node)
        if name in (specs.IMPLIES, specs.IFF) and self.in_spec:
            a = self.cond(node.args[0])
            # As upstream: the premise of `==>` narrows the conclusion (`x is not None ==> x > 0`).
            with self.assuming(self.facts(node.args[0], True) if name == specs.IMPLIES else []):
                b = self.cond(node.args[1])
            return binop("==>" if name == specs.IMPLIES else "<==>", a, b), BOOL
        if name in ("all", "any"):
            return self.all_any(name, node)
        if name == "len" and len(node.args) == 1:
            raw, ty = self.expr(node.args[0], share=False)
            if not ty.is_list:
                raise _err(f"len() of '{ty}' is not supported yet", node)
            return length(raw), INT
        if name == "list":
            if len(node.args) == 0:
                if expected is None or not expected.is_list:
                    raise _err("cannot infer the element type of 'list()'; annotate the variable", node)
                return {"kind": "arrayLiteral", "elems": []}, expected
            raw, ty = self.expr(node.args[0], share=False)
            if len(node.args) != 1 or not ty.is_list:
                raise _err("list(...) is supported on a list (a copy)", node)
            # A copy is the same value in the model. Python allocates a new list, so
            # mark it as a clone: the engine's live-alias check must not treat the
            # copy as an alias of its source (as `[...xs]` in TypeScript).
            return _clone(raw), ty
        if name in ("min", "max") and len(node.args) == 1:
            raw, ty = self.expr(node.args[0], share=False)
            if not (ty.is_list and ty.elem == INT):
                raise _err(f"{name}() of '{ty}' is not supported", node)
            # Python raises ValueError on an empty list; MinOfSeq/MaxOfSeq require |s| > 0.
            return {"kind": "call", "fn": var("MinOfSeq" if name == "min" else "MaxOfSeq"), "args": [raw]}, INT
        if name in ("sum", "sorted", "reversed", "range", "zip", "map", "filter"):
            raise _err(f"'{name}' is not supported {'in specs' if self.in_spec else 'yet'}", node)
        args = [self.expr(a, share=False) for a in node.args]
        if name == "abs":
            if len(args) != 1:
                raise _err("abs() takes one argument", node)
            self.need_int(args[0][1], node, "abs()")
            return math_call("abs", args[0][0]), INT
        if name in ("min", "max") and len(args) >= 2:
            for _, t in args:
                self.need_int(t, node, f"{name}()")
            out = args[0][0]
            for a, _ in args[1:]:
                out = math_call(name, out, a)
            return out, INT
        if name == "bool":
            if len(args) != 1:
                raise _err("bool() takes one argument", node)
            return self.truthy(args[0], node), BOOL
        if name == "int":
            if len(args) != 1 or args[0][1] != INT:
                raise _err("int(...) is supported on an 'int' only (bool-to-int conversion is not)", node)
            return args[0][0], INT
        if name in ("min", "max"):
            raise _err(f"{name}() takes a list or at least two ints", node)
        if hasattr(builtins, name):
            where = "in specs" if self.in_spec else "yet"
            raise _err(f"'{name}' is not supported {where}", node)
        if self.in_spec:
            # Spec-only pass-through: the engine resolves the name (e.g. a ghost
            # function defined in the .dfy proof file), as upstream allows.
            return {"kind": "call", "fn": var(name), "args": [a for a, _ in args]}, ANY
        raise _err(f"unknown function '{name}'", node)

    def pop_parts(self, node: ast.expr, s: ast.stmt) -> tuple[Raw, PyType, Raw] | None:
        """``xs.pop()`` on a list: removes and returns the last element, or raises IndexError on an
        empty list. Modelled exactly as an ordinary checked read ``xs[len(xs) - 1]`` (so the model
        requires a non-empty list, and the value has exactly the element type, also an optional one)
        followed by ``xs = xs[:len(xs) - 1]``. Returns (read, element type, shrink), or None when
        ``node`` is not a ``pop`` call on a list."""
        if not (isinstance(node, ast.Call) and _is_pop(node)):
            return None
        f = node.func
        assert isinstance(f, ast.Attribute)
        rty = self.static_type(f.value)
        if rty is None or not rty.is_list:
            return None
        if node.args or node.keywords:
            raise _err("'pop(i)' is not supported yet; only 'pop()' (the last element)", node)
        if not isinstance(f.value, ast.Name):
            raise _err("nested in-place modification (e.g. 'a[i].pop()') is not supported", node)
        name = f.value.id
        self.no_ghost(name, node)
        self.mutate(name, node)
        assert rty.elem is not None
        last = binop("-", length(var(name)), num(1))
        read = {"kind": "index", "obj": var(name), "idx": last}
        shrink = {"kind": "assign", "target": name, "value": method(var(name), "slice", num(0), copy.deepcopy(last)),
                  "line": s.lineno}
        return read, rty.elem, shrink

    def user_call(self, sig: Signature, node: ast.Call) -> Typed:
        if self.verify_mode and not sig.verified:
            raise _err(f"'{self.sig.name}' calls '{sig.name}', which is not marked '#@ verify'", node)
        if len(node.args) != len(sig.params):
            raise _err(f"'{sig.name}' takes {len(sig.params)} argument(s), got {len(node.args)}", node)
        args: list[Raw] = []
        for a, (pname, pty) in zip(node.args, sig.params):
            # A list passed to a user function may be returned or stored by it: shared.
            raw, ty = self.expr(a, pty, share=True)
            self.expect(ty, pty, a, f"argument '{pname}' of '{sig.name}' gets")
            args.append(raw)
        return {"kind": "call", "fn": var(sig.name), "args": args}, sig.returns

    def quantifier(self, kind: str, node: ast.Call) -> Typed:
        if len(node.args) != 2 or not isinstance(node.args[0], ast.Name):
            raise _err(f"a quantifier is written {kind}(k, P) or {kind}(k: T, P)", node)
        k = node.args[0].id
        ty_text = next((kw.value.value for kw in node.keywords if kw.arg == specs.QUANT_TYPE
                        and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)), None)
        if self.lookup(k) is not None:
            raise _err(f"quantified variable '{k}' shadows an existing name; use a new name", node)
        if ty_text is None:
            kty, vt = INT, "int"
        elif ty_text == "nat":
            kty, vt = INT, "nat"
        else:
            kty = from_type_text(ty_text, node.lineno, self.types)
            if kty.has_tuple:
                raise _err("quantifying over tuples is not supported", node)
            vt = kty.raw
        ir_k = self.binder(k, [])
        self.push()
        self.frames[-1].names[k] = kty
        if ir_k != k:
            self.frames[-1].renames[k] = ir_k
        try:
            body = self.cond(node.args[1])
        finally:
            self.frames.pop()
        return {"kind": kind, "var": ir_k, "varType": vt, "body": body}, BOOL

    # ── specs ────────────────────────────────────────────────

    def spec_typed(self, text: str, line: int, expected: PyType | None = None) -> Typed:
        tree = specs.parse(text, line)
        self.in_spec = True
        try:
            return self.expr(tree, expected)
        finally:
            self.in_spec = False

    def spec_value(self, text: str, line: int) -> Raw:
        """A non-boolean spec expression (e.g. a ``decreases`` measure)."""
        return self.spec_typed(text, line)[0]

    def spec(self, text: str, line: int, *, allow_result: bool = False) -> Raw:
        tree = specs.parse(text, line)
        self.in_spec, self.allow_result = True, allow_result
        try:
            return self.cond(tree)
        finally:
            self.in_spec, self.allow_result = False, False

    # ── aliasing ─────────────────────────────────────────────

    def check_aliasing(self) -> None:
        """The fresh-local rule: a list changed in place must be a local bound only to
        fresh lists and never shared, so no other reference can observe the change."""
        for name, sites in self.mutations.items():
            first = sites[0]
            if name in self.params:
                raise _err(f"cannot modify parameter '{name}' in place (Python would change the caller's "
                           f"list); copy it first, e.g. 'ys = list({name})'", first)
            for b in self.bindings.get(name, []):
                if b.loop:
                    raise _err(f"'{name}' is a loop variable bound to an element of the list being iterated; "
                               "changing it in place would change that list (copy it first)", b.node)
                if not b.fresh:
                    raise _err(f"'{name}' is modified in place, so it must be bound to a fresh list "
                               "(a literal, comprehension, list(...), slice or concatenation)", b.node)
            for u in self.uses.get(name, []):
                if u.shared:
                    raise _err(f"'{name}' is modified in place, so it cannot be shared: store or pass "
                               f"a copy instead (e.g. list({name}))", u.node)


def _clone(raw: Raw) -> Raw:
    """Mark ``raw``, the model of a new list equal to its value, as a fresh clone where the
    engine's alias analysis would otherwise read it as the same object (var/field/index/call)."""
    if raw["kind"] in ("var", "field", "index", "call"):
        return {**raw, "freshClone": True}
    return raw


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_str(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_pop(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "pop"


def _asserted(ty: PyType) -> Raw:
    """A record literal's asserted type (TS `{...} as T`): the engine types it without context."""
    return {"assertedTsType": ty.raw, "assertedType": ty.ty}


def _is_fresh(node: ast.expr) -> bool:
    """``node`` evaluates to a new list no other reference can see."""
    if isinstance(node, (ast.List, ast.ListComp)):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "list":
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return True
    if isinstance(node, ast.IfExp):
        return _is_fresh(node.body) and _is_fresh(node.orelse)
    return False


def _assigned_names(stmts: list[ast.stmt]) -> set[str]:
    out: set[str] = set()
    for s in stmts:
        for n in ast.walk(s):
            targets: list[ast.expr] = []
            if isinstance(n, ast.Assign):
                targets = list(n.targets)
            elif isinstance(n, (ast.AugAssign, ast.AnnAssign, ast.For, ast.NamedExpr)):
                targets = [n.target]
            for t in targets:
                out.update(x.id for x in ast.walk(t) if isinstance(x, ast.Name))
            out.update(_pattern_names(n))
    return out


def _pattern_names(n: ast.AST) -> set[str]:
    """The name a `match` pattern node binds (`case C(x=y)`, `case [*rest]`, `case {**rest}`), if any."""
    if isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name is not None:
        return {n.name}
    if isinstance(n, ast.MatchMapping) and n.rest is not None:
        return {n.rest}
    return set()


def _mutated_names(stmts: list[ast.stmt]) -> set[str]:
    """Variables changed in place by a list method call (`xs.append(...)`, `xs.pop()`)."""
    out: set[str] = set()
    for s in stmts:
        for n in ast.walk(s):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in CHANGES_RECEIVER
                    and isinstance(n.func.value, ast.Name)):
                out.add(n.func.value.id)
    return out


def _live_names(node: ast.expr) -> list[str]:
    """Variables whose list object a `for` loop iterates directly (not a copy): Python's
    iterator would see in-place changes to them."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.IfExp):
        return _live_names(node.body) + _live_names(node.orelse)
    return []


def always_exits(stmts: list[ast.stmt], exhaustive: dict[int, bool] | None = None) -> bool:
    """Every path through ``stmts`` ends in ``return`` or ``raise``. A ``match`` exits only if some case
    always matches (``case _``, or the cases cover the enum / union; ``exhaustive``, keyed by
    ``id(match)``, records what lowering found) and every case exits: Python falls through a
    ``match`` that matches nothing."""
    for s in stmts:
        if isinstance(s, (ast.Return, ast.Raise)):
            return True
        if isinstance(s, ast.Assert) and isinstance(s.test, ast.Constant) and s.test.value is False:
            return True
        if (isinstance(s, ast.If) and always_exits(s.body, exhaustive)
                and always_exits(s.orelse, exhaustive)):
            return True
        if (isinstance(s, ast.Match) and (exhaustive or {}).get(id(s), False)
                and all(always_exits(c.body, exhaustive) for c in s.cases)):
            return True
        if (isinstance(s, ast.While) and isinstance(s.test, ast.Constant) and s.test.value is True
                and not any(isinstance(n, ast.Break) for n in _same_loop_nodes(s.body))):
            return True
    return False


def _same_loop_nodes(stmts: list[ast.stmt]) -> list[ast.AST]:
    """Nodes in ``stmts`` that belong to this loop (not to nested loops or functions)."""
    out: list[ast.AST] = []
    todo: list[ast.AST] = list(stmts)
    while todo:
        n = todo.pop()
        out.append(n)
        if isinstance(n, (ast.For, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(n.orelse if isinstance(n, (ast.For, ast.While)) else [])
            continue
        todo.extend(ast.iter_child_nodes(n))
    return out


def binding_counts(fn: ast.FunctionDef) -> Counter[str]:
    """How often each name is (re)bound or changed in place; > 1 means a mutable `let`."""
    counts: Counter[str] = Counter()
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    counts[t.id] += 1
                elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    counts[t.value.id] += 2
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            t = node.target
            if isinstance(t, ast.Name):
                counts[t.id] += 1 if isinstance(node, ast.AnnAssign) else 2
            elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                counts[t.value.id] += 2
        elif (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
              and isinstance(node.value.func, ast.Attribute) and isinstance(node.value.func.value, ast.Name)):
            counts[node.value.func.value.id] += 2
        elif isinstance(node, ast.Call) and _is_pop(node):
            assert isinstance(node.func, ast.Attribute)
            if isinstance(node.func.value, ast.Name):
                counts[node.func.value.id] += 2  # `x = xs.pop()` changes xs
        elif isinstance(node, ast.Match):
            # Each case binds its captures in its own block, once: a name captured in several
            # cases is still bound once per run.
            for name in {n.name for c in node.cases for n in ast.walk(c.pattern)
                         if isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name is not None}:
                counts[name] += 1
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, (ast.Tuple, ast.List)):
                    for e in t.elts:
                        if isinstance(e, ast.Name):
                            counts[e.id] += 1
    return counts
