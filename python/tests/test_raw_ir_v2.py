"""Raw IR envelope version 2 (LemmaScript >= 0.6.17).

Three engine contracts the frontend must keep, checked over every program the
test suite and the examples extract:

- every type-bearing node carries a well-formed structured ``Ty`` (a port of
  ``checkTypes`` in tools/src/frontend.ts);
- a Python copy (``list(xs)``) is marked ``freshClone`` so the engine's
  live-alias pass does not take it for an alias of its source;
- no binding in a function shadows another (upstream PR #364/#377): the engine
  substitutes and emits comprehension binders by name.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from conftest import LSC, REPO, extract, fn, run_lsc
from lemmascript_python.errors import UnsupportedError
from lemmascript_python.pytypes import BOOL, INT, NONE, list_of
from lemmascript_python.reserved import PREAMBLE_NAMES

HERE = Path(__file__).resolve().parent
CORPUS = sorted((HERE.parent / "examples").glob("*.py")) + sorted((HERE / "golden").glob("*.py")) \
    + sorted((HERE / "difftest_fixtures").glob("*.py"))

TY_KINDS = {"bool", "nat", "int", "real", "string", "void", "null", "array", "tuple", "map", "set", "optional",
            "nullish", "user", "fn", "unknown"}


# ── checkers ─────────────────────────────────────────────────────────

def ty_error(t: Any) -> str | None:
    """Why ``t`` is not a well-formed engine ``Ty`` (tools/src/typedir.ts), or None."""
    if not isinstance(t, dict) or t.get("kind") not in TY_KINDS:
        return f"not a Ty: {t!r}"
    for key in ("elem", "key", "value", "inner", "result"):
        if key in t and (e := ty_error(t[key])) is not None:
            return e
    for key in ("elems", "params"):
        for x in t.get(key, []):
            if (e := ty_error(x)) is not None:
                return e
    k = t["kind"]
    if k in ("array", "set") and "elem" not in t:
        return f"{k} Ty needs elem"
    return None


def check_types(env: dict[str, Any]) -> list[str]:
    """Every rule of the engine's v2 checker, as a list of violations."""
    errs: list[str] = []

    def need(v: Any, where: str) -> None:
        e = "missing" if v is None else ty_error(v)
        if e is not None:
            errs.append(f"{where}: {e}")

    def body(v: Any, where: str) -> None:
        if isinstance(v, list):
            for x in v:
                body(x, where)
            return
        if not isinstance(v, dict):
            return
        k = v.get("kind")
        if k == "let":
            if v["tsType"] is not None:
                need(v.get("type"), f"{where}: let {v['name']}")
            elif "type" in v:
                errs.append(f"{where}: let {v['name']} has a type but tsType null")
        elif k in ("havoc", "emptyCollection"):
            need(v.get("type"), f"{where}: {k}")
        elif k == "ghostLet" and "type" in v:
            need(v["type"], f"{where}: ghostLet {v['name']}")
        elif k == "record" and "assertedTsType" in v:
            need(v.get("assertedType"), f"{where}: record")
        elif k == "lambda":
            if "returnTsType" in v:
                need(v.get("returnTy"), f"{where}: lambda returnTy")
            for p in v["params"]:
                if "tsType" in p:
                    need(p.get("type"), f"{where}: lambda param {p['name']}")
        for key, x in v.items():
            if key not in ("type", "returnTy", "assertedType", "inferredType"):
                body(x, where)

    m = env["module"]
    for f in m["functions"]:
        for p in f["params"]:
            need(p.get("type"), f"{f['name']}: param {p['name']}")
        need(f.get("returnTy"), f"{f['name']}: returnTy")
        body([f["body"], f["requires"], f["ensures"], f["decreases"]], f["name"])
    for d in m["typeDecls"]:
        for fl in [*d.get("fields", []), *(fl for v in d.get("variants", []) for fl in v["fields"])]:
            need(fl.get("type"), f"type {d['name']}: field {fl['name']}")
    assert not (m["classes"] or m["externs"] or m["constants"]), "the frontend emits only functions and typeDecls"
    return errs


def check_bindings(f: dict[str, Any], functions: set[str]) -> list[str]:
    """Bindings that shadow a visible binding, and binders named like a module
    function (which a comprehension's iterable may call)."""
    errs: list[str] = []

    def bind(name: str, scope: list[set[str]], what: str) -> None:
        if any(name in s for s in scope):
            errs.append(f"{f['name']}: {what} '{name}' shadows a visible binding")
        scope[-1].add(name)

    def expr(e: Any, scope: list[set[str]]) -> None:
        if isinstance(e, list):
            for x in e:
                expr(x, scope)
            return
        if not isinstance(e, dict):
            return
        k = e.get("kind")
        if k == "lambda":
            inner = [*scope, set()]
            for p in e["params"]:
                if p["name"] in functions:
                    errs.append(f"{f['name']}: lambda parameter '{p['name']}' is a module function's name")
                bind(p["name"], inner, "lambda parameter")
            expr(e["body"], inner)
            return
        if k in ("forall", "exists"):
            if e["var"] in functions:
                errs.append(f"{f['name']}: quantifier variable '{e['var']}' is a module function's name")
            inner = [*scope, set()]
            bind(e["var"], inner, "quantifier variable")
            expr(e["body"], inner)
            return
        for x in e.values():
            expr(x, scope)

    def block(stmts: list[dict[str, Any]], scope: list[set[str]]) -> None:
        scope = [*scope, set()]
        for s in stmts:
            k = s["kind"]
            if k in ("let", "ghostLet"):
                expr(s["init"], scope)
                bind(s["name"], scope, k)
            elif k == "if":
                expr(s["cond"], scope)
                block(s["then"], scope)
                block(s["else"], scope)
            elif k == "while":
                expr([s["cond"], s["invariants"], s["decreases"], s["doneWith"]], scope)
                block(s["body"], scope)
            elif k == "switch":
                expr(s["expr"], scope)
                for c in s["cases"]:
                    block(c["body"], scope)
                block(s["defaultBody"], scope)
            elif k == "forof":
                expr(s["iterable"], scope)
                inner = [*scope, set()]
                for n in s["names"]:
                    bind(n, inner, "for-of variable")
                expr([s["invariants"], s["doneWith"]], inner)
                block(s["body"], inner)
            else:
                expr(s, scope)

    params = [{p["name"] for p in f["params"]}]
    expr([f["requires"], f["ensures"], f["decreases"]], params)
    block(f["body"], params)
    return errs


def all_errors(env: dict[str, Any]) -> list[str]:
    fns = env["module"]["functions"]
    names = {f["name"] for f in fns}
    return check_types(env) + [e for f in fns for e in check_bindings(f, names)]


# ── the corpus ───────────────────────────────────────────────────────

@pytest.mark.parametrize("path", CORPUS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_corpus_satisfies_the_v2_contract(path: Path) -> None:
    env = extract(path.read_text(), path.name)
    assert env["version"] == 2
    assert all_errors(env) == []


def test_checkers_catch_violations() -> None:
    """The checkers themselves can fail."""
    env = extract("def f(x: int) -> int:\n    y = x\n    return y\n")
    f = env["module"]["functions"][0]
    del f["body"][0]["type"]
    f["params"][0]["type"] = {"kind": "bool_"}
    errs = check_types(env)
    assert any("let y: missing" in e for e in errs) and any("param x" in e for e in errs)
    f["body"].insert(0, {"kind": "let", "name": "x", "mutable": False, "tsType": None, "init": {}, "line": 2})
    assert check_bindings(f, set()) == ["f: let 'x' shadows a visible binding"]


# ── structured types ─────────────────────────────────────────────────

def test_pytype_ty() -> None:
    assert INT.ty == {"kind": "int"} and BOOL.ty == {"kind": "bool"} and NONE.ty == {"kind": "void"}
    assert list_of(list_of(BOOL)).ty == {"kind": "array", "elem": {"kind": "array", "elem": {"kind": "bool"}}}
    # Text the engine parses itself must stay parseSpecType-valid.
    assert (INT.raw, BOOL.raw, list_of(list_of(INT)).raw) == ("int", "boolean", "int[][]")


def test_untyped_spec_lambda_leaves_its_types_out() -> None:
    """A comprehension over a ghost (pass-through) function's result has no known type;
    the lambda omits it rather than crashing (it used to raise KeyError)."""
    f = fn("def f(xs: list[int]) -> int:\n    #@ ensures len([h(x) for x in xs]) == len(xs)\n    return 0\n")
    lam = f["ensures"][0]["left"]["obj"]["args"][0]
    assert lam["kind"] == "lambda" and lam["params"] == [{"name": "x", "tsType": "int", "type": {"kind": "int"}}]
    assert "returnTsType" not in lam and "returnTy" not in lam
    with pytest.raises(UnsupportedError, match="'==' between 'list\\[int\\]' and 'list\\[any\\]'"):
        extract("def f(xs: list[int]) -> list[int]:\n    #@ ensures result == [h(x) for x in xs]\n    return xs\n")


# ── copies are fresh clones ──────────────────────────────────────────

def ret(f: dict[str, Any]) -> Any:
    return f["body"][-1]["value"]


def test_list_copy_is_a_fresh_clone() -> None:
    b = fn("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    ys.append(1)\n    return len(xs) + len(ys)\n")["body"]
    assert b[0]["init"] == {"kind": "var", "name": "xs", "freshClone": True}
    g = fn("def f(g: list[list[int]], i: int) -> list[int]:\n    #@ requires 0 <= i < len(g)\n    return list(g[i])\n")
    assert ret(g)["kind"] == "index" and ret(g)["freshClone"] is True


def test_identity_comprehension_is_a_fresh_clone() -> None:
    """`[x for x in xs]` lowers to `xs` itself, so it is a clone too."""
    assert ret(fn("def f(xs: list[int]) -> list[int]:\n    return [x for x in xs]\n")) == \
        {"kind": "var", "name": "xs", "freshClone": True}


@pytest.mark.parametrize("expr", ["xs[:]", "xs + []", "[x + 0 for x in xs]", "[x for x in xs if x > 0]", "xs[1:]"])
def test_other_fresh_lists_need_no_mark(expr: str) -> None:
    """Slices, concatenations and comprehensions lower to calls (`slice`, `map`, `filter`)
    and binops, which the alias pass already treats as fresh values."""
    r = ret(fn(f"def f(xs: list[int]) -> list[int]:\n    return {expr}\n"))
    assert r["kind"] in ("call", "binop") and "freshClone" not in r


def test_list_of_a_non_copy_is_not_marked() -> None:
    r = ret(fn("def f(xs: list[int]) -> list[int]:\n    return list([1, 2])\n"))
    assert r == {"kind": "arrayLiteral", "elems": [{"kind": "num", "value": 1}, {"kind": "num", "value": 2}]}


# ── binding uniqueness ───────────────────────────────────────────────

def lambda_param(e: dict[str, Any]) -> str:
    return e["args"][0]["params"][0]["name"]  # type: ignore[no-any-return]


def test_binder_named_like_a_called_function_is_freshened() -> None:
    """`[f + 1 for f in f(xs)]` is legal Python: the iterable is evaluated outside the
    comprehension. The engine would emit `exists f :: f in f(xs)` (capture)."""
    src = ("def f(xs: list[int]) -> list[int]:\n    return xs\n\n\n"
           "def g(xs: list[int]) -> list[int]:\n    return [f + 1 for f in f(xs)]\n\n\n"
           "def h(xs: list[int]) -> bool:\n"
           "    #@ ensures result == any(f > 1 for f in f(xs))\n"
           "    return any(f > 1 for f in f(xs))\n")
    env = extract(src)
    assert all_errors(env) == []
    g, h = env["module"]["functions"][1:]
    assert lambda_param(ret(g)) == "f2" and ret(g)["fn"]["obj"] == {"kind": "call", "fn": {"kind": "var", "name": "f"},
                                                                    "args": [{"kind": "var", "name": "xs"}]}
    assert ret(g)["args"][0]["body"]["left"] == {"kind": "var", "name": "f2"}
    assert h["ensures"][0]["right"]["var"] == "f2"
    assert lambda_param(ret(h)) == "f3"


def test_binder_named_like_a_later_local_is_freshened() -> None:
    b = fn("def g(xs: list[int]) -> int:\n    ys = [x + 1 for x in xs]\n    x = 5\n    return x + len(ys)\n")["body"]
    assert lambda_param(b[0]["init"]) == "x2"
    assert b[1]["name"] == "x"


def test_sibling_comprehensions_may_reuse_a_name() -> None:
    env = extract("def g(xs: list[int]) -> int:\n    ys = [x + 1 for x in xs]\n    zs = [x * 2 for x in ys]\n"
                  "    return len(zs) if all(x > 0 for x in zs) else 0\n")
    assert all_errors(env) == []
    b = env["module"]["functions"][0]["body"]
    assert lambda_param(b[0]["init"]) == lambda_param(b[1]["init"]) == "x"


def test_spec_binder_named_like_a_later_local_keeps_its_name() -> None:
    """A spec binder is not in the scope of a local bound later (resolve's rule), so it
    keeps its spelling; one named like a module function is freshened."""
    env = extract("def k(x: int) -> int:\n    return x\n\n\n"
                  "def g(xs: list[int]) -> int:\n    #@ requires forall(i, 0 <= i < len(xs) ==> xs[i] > 0)\n"
                  "    #@ requires forall(k, 0 <= k < len(xs) ==> xs[k] > 0)\n"
                  "    i = 1\n    return i\n")
    assert all_errors(env) == []
    q1, q2 = env["module"]["functions"][1]["requires"]
    assert q1["var"] == "i"
    assert q2["var"] == "k2" and q2["body"]["right"]["left"]["idx"] == {"kind": "var", "name": "k2"}


def test_nested_comprehension_binders_are_distinct() -> None:
    env = extract("def g(xs: list[list[int]]) -> int:\n    ys = [[y + 1 for y in x] for x in xs]\n    return len(ys)\n")
    assert all_errors(env) == []


@pytest.mark.parametrize("src, msg, line", [
    # A binder that would shadow a visible binding stays an error (as before the port).
    ("def g(xs: list[list[int]]) -> int:\n    ys = [[x for x in x] for x in xs]\n    return len(ys)\n",
     "comprehension variable 'x' shadows", 2),
    ("def g(x: list[int]) -> list[int]:\n    return [x + 1 for x in x]\n", "comprehension variable 'x' shadows", 2),
    ("def g(k: int) -> int:\n    #@ requires forall(k, k > 0)\n    return k\n", "quantified variable 'k' shadows", 2),
    # A ghost may not redeclare a visible name (it used to replace it silently).
    ("def f(x: int) -> int:\n    y = 1\n    #@ ghost y: int = 0\n    return x\n", "ghost variable 'y' would shadow", 3),
    ("def f(x: int) -> int:\n    #@ ghost x: int = 0\n    return 1\n", "ghost variable 'x' would shadow", 2),
    ("def f(x: int) -> int:\n    y = 1\n    if x > 0:\n        #@ ghost y: int = 0\n        pass\n    return y\n",
     "ghost variable 'y' would shadow", 4),
    # A finished loop's counter is unreadable in Python but still declared in the model.
    ("def f(n: int) -> int:\n    s = 0\n    for i in range(n):\n        s += 1\n    #@ ghost i: int = 0\n    return s\n",
     "ghost variable 'i' would shadow", 5),
    # A loop counter may not be a ghost (code would assign it).
    ("def f(n: int) -> int:\n    s = 0\n    #@ ghost i: int = 0\n    for i in range(n):\n        s += 1\n    return s\n",
     "ghost variable 'i' cannot be a loop variable", 4),
    ("def f(xs: list[int]) -> int:\n    s = 0\n    #@ ghost i: int = 0\n    for i, x in enumerate(xs):\n        s += x\n"
     "    return s\n", "ghost variable 'i' cannot be a loop variable", 4),
])
def test_shadowing_is_rejected(src: str, msg: str, line: int) -> None:
    with pytest.raises(UnsupportedError) as exc:
        extract(src)
    assert msg in str(exc.value) and exc.value.line == line, str(exc.value)


def test_ghost_after_its_scope_and_sibling_lets_are_not_shadowing() -> None:
    env = extract("def f(x: int) -> int:\n    if x > 0:\n        #@ ghost y: int = 0\n        z = 1\n    else:\n"
                  "        z = 2\n    y = 2\n    return y\n")
    assert all_errors(env) == []


# ── reserved names follow the engine's preamble ──────────────────────

@pytest.mark.lsc
def test_reserved_names_cover_every_preamble_helper(tmp_path: Path) -> None:
    """A user name equal to a Dafny preamble helper would resolve to the helper. The
    v0.6.17 preambles added helpers (CallbackIndices, TruncReal, ...) the list lacked."""
    if not Path(LSC[0]).exists():
        pytest.skip("lsc not installed (run npm ci at the repository root)")
    script = tmp_path / "names.ts"
    script.write_text(f'import {{ DAFNY_HELPER_NAMES }} from "{REPO / "tools" / "src" / "dafny-emit.ts"}";\n'
                      "console.log(JSON.stringify([...DAFNY_HELPER_NAMES]));\n")
    r = subprocess.run([LSC[0], str(script)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert set(json.loads(r.stdout)) - PREAMBLE_NAMES == set()


# ── the engine's live-alias check on frontend output ─────────────────

ALIAS_CASES = {
    "copy": ("def f(xs: list[int]) -> int:\n    ys = list(xs)\n    ys.append(1)\n    return len(xs) + len(ys)\n",
             None),
    "identity_comprehension": ("def f(xs: list[int]) -> int:\n    ys = [x for x in xs]\n    ys.append(1)\n"
                               "    return len(xs) + len(ys)\n", None),
    # Conservative engine rule (TypeScript gets the same error): a snapshot of an
    # element of `grid` is an alias of `grid` to the engine.
    "element_snapshot": ("def f(n: int) -> int:\n    grid: list[list[int]] = [[1, 2], [3]]\n    s = 0\n"
                         "    for x in grid[0]:\n        grid[1] = [x]\n        s += x\n    return s\n",
                         "Live-alias mutation in `f`: mutating `grid`"),
    "element_snapshot_copy": ("def f(n: int) -> int:\n    grid: list[list[int]] = [[1, 2], [3]]\n    s = 0\n"
                              "    for x in list(grid[0]):\n        grid[1] = [x]\n        s += x\n    return s\n",
                              None),
}


@pytest.mark.lsc
@pytest.mark.parametrize("case", ALIAS_CASES)
def test_live_alias_check_on_python_output(case: str, tmp_path: Path) -> None:
    src, error = ALIAS_CASES[case]
    (tmp_path / "a.py").write_text(src)
    r = run_lsc(["gen", "--backend=dafny", "a.py"], tmp_path)
    if error is None:
        assert r.returncode == 0, r.stderr + r.stdout
    else:
        assert r.returncode != 0 and error in r.stderr + r.stdout, r.stderr + r.stdout
