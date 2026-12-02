"""Differential soundness harness: Python vs. the compiled Dafny model.

The harness must pass the verified examples and, just as importantly, must be
able to fail: each `difftest_fixtures/` model below diverges from its Python
source in one specific way, and the matching test asserts the harness says so.
"""
from __future__ import annotations

import dataclasses
import enum
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple, Optional, TypedDict, TypeVar, Union

import pytest
from hypothesis import given, settings

from conftest import LSC, has_dafny
from lemmascript_python import contracts, specs
from lemmascript_python.contracts import FnContract
from lemmascript_python.difftest import kinds, model, runner, specs_eval, strategies, values
from lemmascript_python.difftest.runner import Config, Target, Verdict

F = TypeVar("F", bound=Callable[..., Any])
_DAFNY_MARKS = [
    pytest.mark.dafny,
    pytest.mark.skipif(not has_dafny(), reason="dafny not on PATH"),
    pytest.mark.skipif(not Path(LSC[0]).exists(), reason="lsc not installed (run npm ci at the repository root)"),
]


def needs_dafny(f: F) -> F:
    """Tests that build a model (lsc + dafny); the rest are pure unit tests."""
    for m in reversed(_DAFNY_MARKS):
        f = m(f)
    return f


HERE = Path(__file__).resolve().parent
EXAMPLES = sorted((HERE.parent / "examples").glob("*.py"))
GOLDEN = sorted((HERE / "golden").glob("*.py"))
FIXTURES = HERE / "difftest_fixtures"


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One translation cache for the whole module, kept out of the user's cache."""
    return tmp_path_factory.mktemp("difftest-cache")


def check(path: Path, cache: Path, **kw: object) -> dict[str, Verdict]:
    cfg = Config(cache_dir=cache, **kw)  # type: ignore[arg-type]
    return {v.function: v for v in runner.check_file(path, cfg)}


def test_profile_is_deterministic() -> None:
    prof = settings.get_profile(runner.HYPOTHESIS_PROFILE)
    assert prof.derandomize is True
    assert prof.database is None


@needs_dafny
@pytest.mark.parametrize("path", EXAMPLES + GOLDEN, ids=[f"{p.parent.name}/{p.stem}" for p in EXAMPLES + GOLDEN])
def test_examples_pass(path: Path, cache: Path) -> None:
    verdicts = check(path, cache)
    assert verdicts, f"no functions checked in {path.name}"
    for v in verdicts.values():
        known = KNOWN_FINDINGS.get((path.parent.name, path.stem, v.function))
        if known is not None:
            # A real divergence the harness found and the example still has:
            # it must keep being reported, exactly so, until it is fixed.
            kind, text = known
            assert v.status == "ISSUE" and v.kind == kind and text in v.detail, v.describe()
            continue
        assert v.status == "PASSED", v.describe()
        # Small (finite, e.g. all-bool or no-argument) spaces are enumerated exhaustively.
        assert v.accepted >= Config().min_accepted or "exhaustive" in v.detail, v.describe()


#: (directory, module, function) → (finding kind, detail text) for divergences
#: between a verified example and its Python behaviour that are still open.
KNOWN_FINDINGS: dict[tuple[str, str, str], tuple[str, str]] = {}


@needs_dafny
def test_example_names_cover_every_function(cache: Path) -> None:
    verdicts = check(HERE.parent / "examples" / "sign.py", cache)
    assert set(verdicts) == {"sign", "abs_val", "max3", "is_even"}


# --- the guard must be able to fail ----------------------------------------


@needs_dafny
def test_bad_mod_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "bad_mod.py", cache)["py_mod"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"
    assert v.counterexample is not None
    a, b = v.counterexample["a"], v.counterexample["b"]
    assert b < 0 and a % b != 0  # floored and Euclidean `%` only differ here
    assert v.python_result == a % b


@needs_dafny
def test_bad_div_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "bad_div.py", cache)["py_div"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"
    assert v.counterexample is not None
    a, b = v.counterexample["a"], v.counterexample["b"]
    assert a % b != 0 and b < 0


@needs_dafny
def test_precondition_disagreement_is_an_issue(cache: Path) -> None:
    # The fixture's own model reads `x > 0` faithfully; inject a Dafny-side
    # reading that also admits 0 and check the agreement check notices.
    v = check(FIXTURES / "bad_pre.py", cache,
              dafny_pre_overrides={"positive_id": lambda x: x >= 0})["positive_id"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "precondition disagreement"
    assert v.counterexample == {"x": 0}


@needs_dafny
def test_bad_pre_fixture_passes_without_injection(cache: Path) -> None:
    v = check(FIXTURES / "bad_pre.py", cache)["positive_id"]
    assert v.status == "PASSED", v.describe()


@needs_dafny
def test_ensures_false_on_python_result_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "post_violation.py", cache)["ident"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "ensures false on the Python result"
    assert v.counterexample == {"x": 0}
    assert "result > x" in v.detail


@needs_dafny
def test_python_raising_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "raises.py", cache)["checked_half"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "python raised"
    assert v.counterexample == {"x": 101}
    assert "ValueError" in v.detail


@needs_dafny
def test_injected_model_divergence_is_an_issue(cache: Path) -> None:
    v = check(HERE.parent / "examples" / "clamp.py", cache,
              model_overrides={"clamp": lambda x, lo, hi: x})["clamp"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"


@needs_dafny
def test_result_type_mismatch_is_an_issue(cache: Path) -> None:
    v = check(HERE.parent / "examples" / "sign.py", cache,
              model_overrides={"is_even": lambda n: int(n % 2 == 0)})["is_even"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"


# --- not checked -------------------------------------------------------------


@needs_dafny
def test_narrow_precondition_is_not_checked(cache: Path) -> None:
    v = check(FIXTURES / "narrow_pre.py", cache)["needle"]
    assert v.status == "NOT CHECKED", v.describe()
    assert v.accepted < Config().min_accepted
    assert "accepted" in v.detail


@needs_dafny
def test_min_accepted_is_configurable(cache: Path) -> None:
    v = check(FIXTURES / "bad_pre.py", cache, max_examples=40, min_accepted=1000)["positive_id"]
    assert v.status == "NOT CHECKED", v.describe()


@needs_dafny
def test_slow_inputs_are_skipped_not_passed(cache: Path) -> None:
    def slow(x: int, lo: int, hi: int) -> int:
        time.sleep(1)
        return x

    v = check(HERE.parent / "examples" / "clamp.py", cache, max_examples=5, min_accepted=1,
              call_timeout=0.05, model_overrides={"clamp": slow})["clamp"]
    assert v.status == "NOT CHECKED", v.describe()
    assert v.accepted == 0 and "skipped" in v.detail


def test_a_swallowed_timeout_fires_again() -> None:
    # The alarm can land where it is lost (a `finally`/`except` in user code,
    # or Hypothesis' gc callback, which only logs exceptions): the limit must
    # still stop the input, not let it run unbounded.
    def stubborn(x: int) -> int:
        try:
            time.sleep(0.3)
        except BaseException:  # noqa: S110 - the first alarm is lost here
            pass
        time.sleep(0.3)
        return x

    v = run(target(contract("f", [("x", "int")], "int"), stubborn, lambda x: x),
            max_examples=3, min_accepted=1, extra_rounds=0, call_timeout=0.02)
    assert v.status == "NOT CHECKED" and v.accepted == 0 and "skipped" in v.detail, v.describe()


def _patch_clamp(monkeypatch: pytest.MonkeyPatch, **extra: tuple[tuple[str, int], ...]) -> None:
    """Make `contracts.load` add spec clauses to clamp's contract (the M1
    frontend rejects quantifiers, so a real source cannot carry them yet)."""
    real = contracts.load

    def load(p: str | Path) -> dict[str, FnContract]:
        out = {}
        for n, c in real(p).items():
            for field, clauses in extra.items():
                c = dataclasses.replace(c, **{field: getattr(c, field) + clauses})
                plain = field.removesuffix("_src")
                c = dataclasses.replace(c, unevaluable=True, **{plain: getattr(c, plain) + [
                    specs.to_python(specs.parse(t, ln)) for t, ln in clauses]})
            out[n] = c
        return out

    monkeypatch.setattr(contracts, "load", load)


@needs_dafny
def test_unbounded_quantifier_is_not_checked(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_clamp(monkeypatch, ensures_src=(("forall(k, k * 0 == 0)", 7),))
    v = check(HERE.parent / "examples" / "clamp.py", cache)["clamp"]
    assert v.status == "NOT CHECKED", v.describe()
    assert "unbounded quantifier" in v.detail


@needs_dafny
def test_bounded_quantifier_is_checked(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `unevaluable` is set (as contracts.load does for any quantifier), but the
    # evaluator can bound it, so the function is checked after all.
    _patch_clamp(monkeypatch, ensures_src=(("forall(k, 0 <= k < 3 ==> result + k >= lo + k)", 7),))
    v = check(HERE.parent / "examples" / "clamp.py", cache)["clamp"]
    assert v.status == "PASSED", v.describe()
    assert "precondition agreement not checked" not in v.detail


@needs_dafny
def test_quantified_requires_skips_precondition_agreement(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_clamp(monkeypatch, requires_src=(("forall(k, 0 <= k < 3 ==> lo + k <= hi + k)", 5),))
    v = check(HERE.parent / "examples" / "clamp.py", cache)["clamp"]
    assert v.status == "PASSED", v.describe()
    assert "precondition agreement not checked: quantified requires" in v.detail


@needs_dafny
def test_quantified_ensures_false_is_an_issue(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_clamp(monkeypatch, ensures_src=(("exists(k, lo <= k <= hi and k == result + 1)", 7),))
    v = check(HERE.parent / "examples" / "clamp.py", cache)["clamp"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "ensures false on the Python result"


@needs_dafny
def test_unsupported_source_is_not_checked(tmp_path: Path, cache: Path) -> None:
    src = tmp_path / "quant.py"
    src.write_text(
        "def q(x: int) -> int:\n"
        "    #@ ensures forall(k, k * 0 == 0)\n"
        "    return x\n"
    )
    [v] = runner.check_file(src, Config(cache_dir=cache))
    assert v.status == "NOT CHECKED", v.describe()
    # M1 rejects the quantifier outright; once the frontend accepts it, the
    # evaluator must still refuse to sample an unbounded one.
    assert "cannot read contracts" in v.detail or "unbounded quantifier" in v.detail


@needs_dafny
def test_verify_mode_module(tmp_path: Path, cache: Path) -> None:
    src = tmp_path / "opt_in.py"
    src.write_text(
        "def helper(x: int) -> int:\n"
        "    return x * x\n"
        "\n"
        "\n"
        "def nonneg_sq(x: int) -> int:\n"
        "    #@ verify\n"
        "    #@ requires x != 0\n"
        "    #@ ensures result > 0\n"
        "    return x * x\n"
    )
    verdicts = check(src, cache)
    assert set(verdicts) == {"nonneg_sq"}
    assert verdicts["nonneg_sq"].status == "PASSED", verdicts["nonneg_sq"].describe()


@needs_dafny
def test_requires_calling_a_module_function(tmp_path: Path, cache: Path) -> None:
    src = tmp_path / "callpre.py"
    src.write_text(
        "def is_pos(x: int) -> bool:\n"
        "    return x > 0\n"
        "\n"
        "\n"
        "def half_pos(x: int) -> int:\n"
        "    #@ requires is_pos(x)\n"
        "    #@ ensures 0 <= result < x\n"
        "    return x // 2\n"
    )
    verdicts = check(src, cache)
    assert verdicts["half_pos"].status == "PASSED", verdicts["half_pos"].describe()
    assert verdicts["is_pos"].status == "PASSED", verdicts["is_pos"].describe()


@needs_dafny
def test_no_artifacts_generates_model_without_touching_source_dir(tmp_path: Path, cache: Path) -> None:
    src = tmp_path / "clamp.py"
    shutil.copy(HERE.parent / "examples" / "clamp.py", src)
    v = check(src, cache)["clamp"]
    assert v.status == "PASSED", v.describe()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clamp.py"]


# --- caching -----------------------------------------------------------------


@needs_dafny
def test_second_build_hits_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    real = model.dafny_translate

    def counting(files: list[Path], out: Path, std: bool) -> None:
        calls.append([f.name for f in files])
        real(files, out, std)

    monkeypatch.setattr(model, "dafny_translate", counting)
    path = HERE.parent / "examples" / "clamp.py"
    first = model.build(path, cache_dir=tmp_path)
    assert len(calls) == 1
    second = model.build(path, cache_dir=tmp_path)
    assert len(calls) == 1, "second build re-ran dafny"
    assert first.key == second.key
    assert second.model_fn("clamp")(5, 0, 3) == 3


@needs_dafny
def test_cache_key_tracks_model_content(tmp_path: Path) -> None:
    src = tmp_path / "clamp.py"
    shutil.copy(HERE.parent / "examples" / "clamp.py", src)
    a = model.build(src, cache_dir=tmp_path / "c")
    proof = (HERE.parent / "examples" / "clamp.dfy").read_text() + "\n// a proof addition\n"
    (tmp_path / "clamp.dfy").write_text(proof)
    b = model.build(src, cache_dir=tmp_path / "c")
    assert a.key != b.key
    assert b.model_source == tmp_path / "clamp.dfy"


@needs_dafny
def test_cli_exit_codes(cache: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from lemmascript_python.difftest.__main__ import main

    base = ["--cache-dir", str(cache), "--max-examples", "100", "--min-accepted", "20"]
    assert main([str(HERE.parent / "examples" / "clamp.py"), *base]) == 0
    assert "PASSED" in capsys.readouterr().out
    assert main([str(FIXTURES / "bad_mod.py"), *base]) == 1
    out = capsys.readouterr().out
    assert "ISSUE" in out and "py_mod" in out
    assert main([str(FIXTURES / "narrow_pre.py"), *base]) == 2
    assert "NOT CHECKED" in capsys.readouterr().out


# --- list kinds: strategies --------------------------------------------------


def _collect(kinds: list[str], n: int = 300) -> list[tuple[Any, ...]]:
    seen: list[tuple[Any, ...]] = []

    @settings(settings.get_profile(runner.HYPOTHESIS_PROFILE), max_examples=n)
    @given(strategies.for_params(kinds))
    def collect(xs: tuple[Any, ...]) -> None:
        seen.append(xs)

    collect()
    return seen


def test_supported_kinds() -> None:
    for k in ("int", "bool", "list[int]", "list[bool]", "list[list[int]]"):
        assert strategies.supported(k), k
    for k in ("None", "str", "list[str]", "list[]", "list[int", "dict[int, int]", "list[list[float]]"):
        assert not strategies.supported(k), k


def test_list_strategy_shapes() -> None:
    lists = [xs for (xs,) in _collect(["list[int]"])]
    assert all(isinstance(x, list) and len(x) <= 8 for x in lists)
    assert all(isinstance(e, int) and not isinstance(e, bool) for x in lists for e in x)
    assert [] in lists
    assert any(len(x) >= 3 and x == sorted(x) and len(set(x)) > 1 for x in lists), "no sorted lists"
    assert any(x != sorted(x) for x in lists), "only sorted lists"
    assert any(len(x) >= 3 and 0 in x and min(x) >= 0 and len(set(x)) < len(x) for x in lists), "no small naturals"


def test_nested_list_strategy() -> None:
    lists = [xs for (xs,) in _collect(["list[list[bool]]"], 100)]
    assert all(isinstance(inner, list) and all(isinstance(b, bool) for b in inner) for x in lists for inner in x)
    assert any(x and any(inner for inner in x) for x in lists)


def test_pinned_lists() -> None:
    pins = [xs for (xs,) in strategies.pinned(["list[int]"])]
    for want in ([], [0], [-1], [1, 1]):
        assert want in pins, want
    assert any(len(x) >= 3 and x == sorted(x) for x in pins)
    assert any(len(x) >= 3 and x == sorted(x, reverse=True) for x in pins)
    assert any(2**63 in x for x in pins)
    nested = [xs for (xs,) in strategies.pinned(["list[list[int]]"])]
    assert [] in nested and [[]] in nested


def test_index_like_values() -> None:
    def hits(rows: list[tuple[Any, ...]]) -> set[str]:
        out = set()
        for xs, i in rows:
            n = len(xs)
            for name, v in (("-len-1", -n - 1), ("-len", -n), ("-1", -1), ("len-1", n - 1), ("len", n)):
                if n >= 2 and i == v:
                    out.add(name)
        return out

    want = {"-len-1", "-len", "-1", "len-1", "len"}
    assert hits(strategies.pinned(["list[int]", "int"])) == want
    assert hits(_collect(["list[int]", "int"])) == want


def test_finite_space_excludes_lists() -> None:
    assert strategies.finite_space(["list[bool]"]) is None


# --- list kinds: values --------------------------------------------------------


def test_kind_aware_equality() -> None:
    assert values.same("list[int]", [1, 2], [1, 2])
    assert not values.same("list[int]", [1], [True])
    assert not values.same("list[bool]", [True], [1])
    assert not values.same("list[int]", [1, 2], (1, 2))
    assert not values.same("list[int]", [1, 2], [1, 2, 3])
    assert values.same("list[list[int]]", [[1], []], [[1], []])
    assert not values.same("list[list[int]]", [[1], []], [[1], [0]])
    assert not values.same("int", 1, True)


def test_freeze_is_hashable_and_kind_preserving() -> None:
    a = values.freeze(([[1], [2, 3]], 4))
    assert hash(a) == hash(values.freeze(([[1], [2, 3]], 4)))
    assert a != values.freeze(([[1], [2]], 4))
    assert values.freeze(([],)) != values.freeze(((),))


def test_dafny_seq_conversion() -> None:
    _dafny = pytest.importorskip("_dafny")
    v = [[1, 2], [], [3]]
    d = values.to_dafny("list[list[int]]", v)
    assert isinstance(d, _dafny.Seq) and all(isinstance(e, _dafny.Seq) for e in d)
    assert values.from_dafny("list[list[int]]", d) == v
    assert values.to_dafny("int", 5) == 5
    # A model returning the wrong shape is passed through for `same` to reject.
    assert values.from_dafny("list[int]", 7) == 7
    adapted = values.adapt(lambda xs, n: _dafny.Seq(list(xs)[n:]), ["list[int]", "int"], "list[int]")
    assert adapted([1, 2, 3], 1) == [2, 3]


# --- the spec evaluator ------------------------------------------------------


def ev(text: str, **env: Any) -> Any:
    return specs_eval.compile_spec(text, 1).evaluate(env)


def test_eval_implies_and_iff() -> None:
    assert ev("x > 0 ==> x != 0", x=0) is True
    assert ev("x > 0 ==> x == 2", x=1) is False
    assert ev("len(xs) > 0 ==> xs[0] > 0", xs=[]) is True  # short-circuits
    assert ev("(x > 0) <==> (x >= 1)", x=0) is True
    assert ev("(x > 0) <==> (x >= 0)", x=0) is False


def test_eval_bounded_forall() -> None:
    spec = "forall(k, 0 <= k < len(xs) ==> xs[k] >= 0)"
    assert ev(spec, xs=[]) is True
    assert ev(spec, xs=[1, 2]) is True
    assert ev(spec, xs=[1, -1]) is False
    assert ev("forall(k: int, 0 <= k < n ==> k * k >= k)", n=50) is True
    assert ev("forall(k, k >= 1 ==> len(xs) > k ==> xs[k - 1] <= xs[k])", xs=[1, 2, 2, 5]) is True
    assert ev("forall(k, k >= 1 ==> len(xs) > k ==> xs[k - 1] <= xs[k])", xs=[1, 2, 0]) is False
    assert ev("forall(k, a < k and k <= b ==> k > a)", a=-3, b=4) is True
    assert ev("forall(k, k in range(a, b) ==> k < b)", a=0, b=10) is True


def test_eval_bounded_exists() -> None:
    spec = "exists(k, 0 <= k < len(xs) and xs[k] == 0)"
    assert ev(spec, xs=[3, 0]) is True
    assert ev(spec, xs=[3, 1]) is False
    assert ev(spec, xs=[]) is False


def test_eval_membership_premise() -> None:
    assert ev("forall(k, k in xs ==> k > 0)", xs=[1, 2]) is True
    assert ev("forall(k, k in xs ==> k > 0)", xs=[1, 0]) is False
    assert ev("exists(k, k in xs and k == 3)", xs=[1, 3]) is True
    assert ev("exists(k, k in xs and k == 3)", xs=[]) is False


def test_eval_nested_quantifiers_and_shadowing() -> None:
    spec = "forall(i, 0 <= i < len(xs) ==> forall(j, i < j < len(xs) ==> xs[i] <= xs[j]))"
    assert ev(spec, xs=[1, 2, 2, 9]) is True
    assert ev(spec, xs=[1, 3, 2]) is False
    assert ev("forall(x, 0 <= x < 3 ==> x < 3)", x=100) is True


def test_eval_guard_inside_same_kind_quantifier() -> None:
    # `i` is bounded only through the inner quantifier's guard, and its upper
    # bound only transitively (i < j < len(xs)).
    dup = "exists(i, exists(j, 0 <= i < j < len(xs) and xs[i] == xs[j]))"
    assert ev(dup, xs=[1, 2, 1]) is True
    assert ev(dup, xs=[1, 2, 3]) is False
    assert ev(dup, xs=[]) is False
    distinct = "forall(i, forall(j, 0 <= i < j < len(xs) ==> xs[i] != xs[j]))"
    assert ev(distinct, xs=[1, 2, 3]) is True
    assert ev(distinct, xs=[3, 2, 3]) is False
    assert ev("forall(k, 0 <= k <= n <= 5 ==> k <= 5)", n=3) is True  # k <= 5 transitively
    assert ev("forall(k, 10 > n >= k > 0 ==> k < 10)", n=4) is True  # descending chain
    assert ev("forall(k, 0 <= k == m < 4 ==> k == m)", m=2) is True


def test_eval_result_globals_and_native_all() -> None:
    def double(n: int) -> int:
        return 2 * n

    assert ev("forall(k, 0 <= k < len(result) ==> result[k] == double(xs[k]))",
              xs=[1, 2], result=[2, 4], double=double) is True
    assert ev("all(xs[k] <= xs[k + 1] for k in range(len(xs) - 1))", xs=[1, 2, 3]) is True
    assert ev("any(x == 2 for x in xs)", xs=[1, 3]) is False


@pytest.mark.parametrize("text", [
    "forall(k, k * 0 == 0)",
    "forall(k, k >= 0 ==> k + 1 > k)",
    "exists(k, k > x)",
    "forall(k, 0 <= k ==> forall(j, j < k ==> j < k))",
    "forall(k, x < y ==> k == k)",
    "forall(k, k <= k + 1 ==> True)",
    "forall(i, exists(j, 0 <= i < j < 3 ==> True))",  # mixed kinds: no look-through
    "forall(k, 0 <= k < x or k < 3 ==> True)",  # a disjunction bounds nothing
    "forall(k, 0 <= k > 3 ==> True)",  # mixed directions: no upper bound
    "forall(k, forall(k, 0 <= k < 3 ==> True))",  # the inner guard bounds the inner k only
])
def test_eval_unbounded_is_unevaluable(text: str) -> None:
    with pytest.raises(specs_eval.Unbounded):
        specs_eval.compile_spec(text, 3).evaluate({"x": 0, "y": 1})


def test_eval_domain_over_cap_is_unevaluable() -> None:
    spec = specs_eval.compile_spec("forall(k, 0 <= k < n ==> k >= 0)", 1)
    assert spec.evaluate({"n": specs_eval.CAP}) is True
    with pytest.raises(specs_eval.Unbounded):
        spec.evaluate({"n": specs_eval.CAP + 1})


def test_eval_picks_the_smallest_domain() -> None:
    # `k == x` alone bounds the domain to one value even though the interval is huge.
    assert ev("exists(k, 0 <= k < 10**9 and k == x)", x=5) is True
    assert ev("forall(k, k in xs and 0 <= k < 10**9 ==> k >= 0)", xs=[1]) is True


# --- list kinds: the checker (hand-built contracts, no frontend needed) --------


def contract(name: str, params: list[tuple[str, str]], returns: str,
             requires: tuple[str, ...] = (), ensures: tuple[str, ...] = (), **kw: Any) -> FnContract:
    req = tuple((t, 1) for t in requires)
    ens = tuple((t, 2) for t in ensures)
    return FnContract(name, params, returns, [specs.to_python(specs.parse(t, ln)) for t, ln in req],
                      [specs.to_python(specs.parse(t, ln)) for t, ln in ens], requires_src=req, ensures_src=ens, **kw)


def target(c: FnContract, py: runner.Fn, mdl: runner.Fn | None = None, pre: runner.Fn | None = None,
           note: str = "", **globs: Any) -> Target:
    return Target(c, py, mdl or py, pre, dict(globs), pre_note=note)


def run(t: Target, **kw: Any) -> Verdict:
    return runner.check_function(t, Config(**kw))


def test_list_function_passes() -> None:
    c = contract("tail", [("xs", "list[int]")], "list[int]", ("len(xs) > 0",), ("len(result) == len(xs) - 1",))
    v = run(target(c, lambda xs: xs[1:], pre=lambda xs: len(xs) > 0))
    assert v.status == "PASSED", v.describe()
    assert v.accepted >= Config().min_accepted


def test_list_model_divergence_is_an_issue() -> None:
    c = contract("tail", [("xs", "list[int]")], "list[int]", ("len(xs) > 0",))
    v = run(target(c, lambda xs: xs[1:], lambda xs: xs[2:], lambda xs: len(xs) > 0))
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"
    assert v.counterexample is not None and len(v.counterexample["xs"]) == 2  # shrunk


def test_list_sum_dropping_last_is_an_issue() -> None:
    c = contract("total", [("xs", "list[int]")], "int")
    v = run(target(c, lambda xs: sum(xs), lambda xs: sum(xs[:-1])))
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"
    assert v.counterexample is not None and len(v.counterexample["xs"]) == 1 and v.counterexample["xs"][0] != 0


def test_list_result_element_kind_mismatch_is_an_issue() -> None:
    c = contract("flags", [("xs", "list[int]")], "list[bool]")
    v = run(target(c, lambda xs: [x > 0 for x in xs], lambda xs: [int(x > 0) for x in xs]))
    assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()


def test_argument_mutation_is_an_issue() -> None:
    def sneaky(xs: list[int]) -> int:
        xs.sort()
        return len(xs)

    c = contract("count", [("xs", "list[int]")], "int")
    v = run(target(c, sneaky, lambda xs: len(xs)))
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "argument mutated"
    assert v.counterexample is not None
    xs = v.counterexample["xs"]
    assert xs != sorted(xs), "the counterexample must show the argument before the call"
    assert "xs" in v.detail


def test_nested_argument_mutation_is_an_issue() -> None:
    def sneaky(xss: list[list[int]]) -> int:
        if xss:
            xss[0].append(0)
        return len(xss)

    c = contract("count", [("xss", "list[list[int]]")], "int")
    v = run(target(c, sneaky, lambda xss: len(xss)))
    assert v.status == "ISSUE" and v.kind == "argument mutated", v.describe()


def test_list_precondition_disagreement_is_an_issue() -> None:
    c = contract("head", [("xs", "list[int]")], "int", ("len(xs) > 0",))
    v = run(target(c, lambda xs: xs[0] if xs else 0, pre=lambda xs: True))
    assert v.status == "ISSUE" and v.kind == "precondition disagreement", v.describe()
    assert v.counterexample == {"xs": []}


def test_quantified_requires_and_ensures() -> None:
    sorted_req = "forall(i, 0 <= i < len(xs) - 1 ==> xs[i] <= xs[i + 1])"
    c = contract("member", [("xs", "list[int]"), ("x", "int")], "bool", (sorted_req,),
                 ("result == exists(k, 0 <= k < len(xs) and xs[k] == x)",), unevaluable=True)
    v = run(target(c, lambda xs, x: x in xs, note="precondition agreement not checked: quantified requires"))
    assert v.status == "PASSED", v.describe()
    assert "precondition agreement not checked: quantified requires" in v.detail


def test_quantified_ensures_false_on_list_result() -> None:
    c = contract("ident", [("xs", "list[int]")], "list[int]", (),
                 ("forall(k, 0 <= k < len(result) ==> result[k] > 0)",))
    v = run(target(c, lambda xs: list(xs)))
    assert v.status == "ISSUE" and v.kind == "ensures false on the Python result", v.describe()
    assert v.counterexample == {"xs": [0]}


def test_unbounded_quantifier_in_hand_built_contract() -> None:
    c = contract("f", [("x", "int")], "int", (), ("forall(k, k * 0 == 0)",))
    v = run(target(c, lambda x: x))
    assert v.status == "NOT CHECKED", v.describe()
    assert "unbounded quantifier" in v.detail


def test_unevaluable_without_source_is_not_checked() -> None:
    c = FnContract("f", [("x", "int")], "int", [], ["forall(k, k * 0 == 0)"], unevaluable=True)
    v = run(target(c, lambda x: x))
    assert v.status == "NOT CHECKED", v.describe()
    assert "quantifier" in v.detail


def test_quantifier_domain_over_cap_skips_inputs() -> None:
    c = contract("f", [("n", "int")], "int", ("forall(k, 0 <= k < n ==> k >= 0)",))
    v = run(target(c, lambda n: n))
    assert v.status == "PASSED", v.describe()
    assert "quantifier" in v.detail and "skipped" in v.detail


def test_index_like_precondition_is_reachable() -> None:
    c = contract("at_end", [("xs", "list[int]"), ("i", "int")], "int",
                 ("len(xs) > 0", "i == len(xs) or i == -len(xs) - 1"))
    v = run(target(c, lambda xs, i: len(xs)))
    assert v.status == "PASSED", v.describe()


# --- list kinds against real Dafny ----------------------------------------------

SEQ_PROGRAM = """
function Tail(xs: seq<int>): seq<int>
  requires |xs| > 0
{ xs[1..] }

function Firsts(xss: seq<seq<int>>): seq<int>
{ if |xss| == 0 then [] else (if |xss[0]| == 0 then [] else [xss[0][0]]) + Firsts(xss[1..]) }

function Pos(xs: seq<int>): seq<bool>
{ seq(|xs|, i requires 0 <= i < |xs| => xs[i] > 0) }
"""


@needs_dafny
def test_list_conversion_through_real_dafny(tmp_path: Path) -> None:
    name = "LscSeqTest"
    model._translate_into(tmp_path / "e", tmp_path, model.dafny_version(), [(name, SEQ_PROGRAM)])
    mod = model._import(tmp_path / "e" / "out-py", name)
    def fn(dafny_name: str, kinds: list[str], returns: str) -> runner.Fn:
        f = model.resolve(mod.default__, dafny_name)
        assert f is not None, dafny_name
        return values.adapt(f, kinds, returns)

    tail = fn("Tail", ["list[int]"], "list[int]")
    c = contract("tail", [("xs", "list[int]")], "list[int]", ("len(xs) > 0",))
    v = run(target(c, lambda xs: xs[1:], tail, lambda xs: len(xs) > 0))
    assert v.status == "PASSED", v.describe()

    firsts = fn("Firsts", ["list[list[int]]"], "list[int]")
    c = contract("firsts", [("xss", "list[list[int]]")], "list[int]")
    v = run(target(c, lambda xss: [x[0] for x in xss if x], firsts))
    assert v.status == "PASSED", v.describe()

    pos = fn("Pos", ["list[int]"], "list[bool]")
    c = contract("pos", [("xs", "list[int]")], "list[bool]")
    v = run(target(c, lambda xs: [x >= 0 for x in xs], pos))  # wrong on 0
    assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()
    assert v.counterexample == {"xs": [0]}


# --- list kinds end to end ------------------------------------------------------


@needs_dafny
def test_list_fixture_passes(cache: Path) -> None:
    verdicts = check(FIXTURES / "list_ok.py", cache)
    assert set(verdicts) == {"head", "tail", "first_of_first"}
    for v in verdicts.values():
        assert v.status == "PASSED", v.describe()


@needs_dafny
def test_list_model_divergence_fixture_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "list_bad_tail.py", cache)["tail"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "result mismatch"
    assert v.counterexample is not None and len(v.counterexample["xs"]) == 2


@needs_dafny
def test_list_argument_mutation_fixture_is_an_issue(cache: Path) -> None:
    def tail(xs: list[int]) -> list[int]:
        out = xs[1:]
        xs.clear()
        return out

    v = check(FIXTURES / "list_ok.py", cache, python_overrides={"tail": tail})["tail"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "argument mutated"


@needs_dafny
def test_list_quantified_fixture(cache: Path) -> None:
    v = check(FIXTURES / "list_quant.py", cache)["smallest"]
    assert v.status == "PASSED", v.describe()
    assert "precondition agreement not checked: quantified requires" in v.detail


def test_requires_quantified_looks_only_at_requires() -> None:
    ens_only = contract("f", [("xs", "list[int]")], "bool", (),
                        ("forall(k, 0 <= k < len(xs) ==> xs[k] > 0)",), unevaluable=True)
    assert not model.requires_quantified(ens_only)
    assert model.pre_eligible(ens_only)
    req = contract("f", [("xs", "list[int]")], "bool", ("exists(k, k in xs and k > 0)",), unevaluable=True)
    assert model.requires_quantified(req) and not model.pre_eligible(req)
    # Without the source texts, an unevaluable contract may quantify anywhere.
    assert model.requires_quantified(FnContract("f", [("x", "int")], "int", [], [], unevaluable=True))
    assert not model.requires_quantified(FnContract("f", [("x", "int")], "int", ["x > 0"], []))


@needs_dafny
def test_pre_module_build_failure_falls_back(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # E.g. a requires the frontend accepts in a spec but not in a function body.
    real = model.run_lsc

    def failing(args: list[str], cwd: Path) -> str:
        files = list(cwd.glob("*.py"))
        if args[0] in ("gen", "info") and files and model.PRE_PREFIX in files[0].read_text():
            raise model.BuildError("lsc gen failed:\nerror: not supported in a function body")
        return real(args, cwd)

    monkeypatch.setattr(model, "run_lsc", failing)
    v = check(HERE.parent / "examples" / "clamp.py", cache)["clamp"]
    assert v.status == "PASSED", v.describe()
    assert "precondition agreement not checked: synthetic precondition module failed to build" in v.detail


# --- BaseExceptions are findings, not harness exits --------------------------


@pytest.mark.parametrize("exc", [SystemExit(0), KeyboardInterrupt(), GeneratorExit()],
                         ids=lambda e: type(e).__name__)
def test_base_exception_in_python_is_an_issue(exc: BaseException) -> None:
    def py(x: int) -> int:
        if x == 3:
            raise exc
        return x

    v = run(target(contract("f", [("x", "int")], "int"), py, lambda x: x))
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "python raised" and type(exc).__name__ in v.detail
    assert v.counterexample == {"x": 3}


def test_base_exception_in_model_is_an_issue() -> None:
    def mdl(x: int) -> int:
        if x == 3:
            raise SystemExit(1)
        return x

    v = run(target(contract("f", [("x", "int")], "int"), lambda x: x, mdl))
    assert v.status == "ISSUE" and v.kind == "model raised" and "SystemExit" in v.detail, v.describe()


def test_base_exception_in_contracts_is_an_issue() -> None:
    def boom(x: int) -> bool:
        if x == 3:
            raise KeyboardInterrupt
        return True

    c = contract("f", [("x", "int")], "int", ("boom(x)",))
    v = run(target(c, lambda x: x, boom=boom))
    assert v.status == "ISSUE" and v.kind == "requires raised" and "KeyboardInterrupt" in v.detail, v.describe()
    c = contract("f", [("x", "int")], "int", (), ("boom(result)",))
    v = run(target(c, lambda x: x, boom=boom))
    assert v.status == "ISSUE" and v.kind == "ensures raised" and "KeyboardInterrupt" in v.detail, v.describe()


@needs_dafny
def test_system_exit_fixture_is_an_issue(cache: Path) -> None:
    v = check(FIXTURES / "raises_exit.py", cache)["stop_at_three"]
    assert v.status == "ISSUE", v.describe()
    assert v.kind == "python raised" and "SystemExit" in v.detail
    assert v.counterexample == {"x": 3}


# --- the synthetic precondition module -------------------------------------------


def test_pre_source_wraps_requires_in_bool() -> None:
    c = contract("f", [("x", "int"), ("y", "int")], "int", ("x", "x ==> y"))
    src = model.pre_source("", {"f": c})
    assert "return bool(x) and bool(not x or y)" in src or "return bool(x) and bool(not x or bool(y))" in src, src


def test_pre_source_keeps_the_source_annotations() -> None:
    # An inline Literal's kind is a made-up name (`Literal_fast_slow`) the
    # synthetic module could not resolve: it must reuse the source's text.
    src = ('from typing import Literal, Optional\n\n\n'
           'def speed(m: Literal["fast", "slow"], k: Optional[int]) -> int:\n'
           '    #@ requires k is None or k > 0\n'
           '    return 1\n')
    c = contract("speed", [("m", "Literal_fast_slow"), ("k", "Optional[int]")], "int", ("k is None or k > 0",))
    lit = {"Literal_fast_slow": {"kind": "literal", "values": ["fast", "slow"]}}
    c = dataclasses.replace(c, decls=lit)
    out = model.pre_source(src, {"speed": c})
    assert "def lsc_pre_speed(m: Literal['fast', 'slow'], k: Optional[int]) -> bool:" in out, out


@needs_dafny
def test_truthy_requires_build_and_agree(cache: Path) -> None:
    verdicts = check(FIXTURES / "truthy_pre.py", cache)
    for v in verdicts.values():
        assert v.status == "PASSED", v.describe()
        assert "precondition agreement not checked" not in v.detail, v.describe()


@needs_dafny
def test_model_may_use_the_standard_library(cache: Path) -> None:
    # Generated code names `Std.Collections.Seq.*` directly; the per-build
    # wrapper module must still see the top-level `Std`.
    v = check(HERE / "golden" / "comprehensions.py", cache)
    assert v and all(x.status == "PASSED" for x in v.values()), [x.describe() for x in v.values()]


def test_extra_rounds_when_too_few_inputs_accepted() -> None:
    # About 1 in 6 small-natural lists meets this; one round of 60 examples is
    # not enough for 30 distinct accepted inputs, three rounds are.
    c = contract("f", [("xs", "list[int]")], "int",
                 ("forall(i: nat, i < len(xs) ==> xs[i] >= 0)", "exists(j: nat, j < len(xs) and xs[j] == 0)"))
    one = run(target(c, lambda xs: len(xs)), max_examples=60, min_accepted=30, extra_rounds=0)
    assert one.status == "NOT CHECKED", one.describe()
    more = run(target(c, lambda xs: len(xs)), max_examples=60, min_accepted=30, extra_rounds=4)
    assert more.status == "PASSED", more.describe()
    assert more.tried > one.tried
    again = run(target(c, lambda xs: len(xs)), max_examples=60, min_accepted=30, extra_rounds=4)
    assert (again.accepted, again.tried) == (more.accepted, more.tried)  # still deterministic


# === M3 data types ================================================================
#
# Records (dataclass / NamedTuple / TypedDict), enums, Literal aliases, unions
# of frozen dataclasses, Optional and tuples. The Python classes below are the
# "module" the hand-built contracts refer to; DECLS is what the frontend reports
# for them (`FnContract.decls`).


@dataclasses.dataclass(frozen=True)
class Point:
    x: int
    y: int


class Pair(NamedTuple):
    a: int
    flag: bool


class Color(enum.Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class Box(TypedDict):
    items: list[int]
    label: Color


Mode = Literal["fast", "slow"]


@dataclasses.dataclass(frozen=True)
class Circle:
    r: int


@dataclasses.dataclass(frozen=True)
class Square:
    side: int


Shape = Union[Circle, Square]


@dataclasses.dataclass(frozen=True)
class Wrap:
    v: int


@dataclasses.dataclass(frozen=True)
class Line:
    start: Point
    stop: Optional[Point]
    tags: list[Color]


DECLS: dict[str, dict[str, Any]] = {
    "Point": {"kind": "record", "style": "dataclass", "fields": [["x", "int"], ["y", "int"]]},
    "Pair": {"kind": "record", "style": "namedtuple", "fields": [["a", "int"], ["flag", "bool"]]},
    "Box": {"kind": "record", "style": "typeddict", "fields": [["items", "list[int]"], ["label", "Color"]]},
    "Color": {"kind": "enum", "members": ["RED", "GREEN", "BLUE"]},
    "Mode": {"kind": "literal", "values": ["fast", "slow"]},
    "Level": {"kind": "literal", "values": ["high-prio", "low"]},
    "Circle": {"kind": "record", "style": "dataclass", "fields": [["r", "int"]]},
    "Square": {"kind": "record", "style": "dataclass", "fields": [["side", "int"]]},
    "Shape": {"kind": "union", "variants": ["Circle", "Square"]},
    "Wrap": {"kind": "record", "style": "dataclass", "fields": [["v", "int"]]},
    "Line": {"kind": "record", "style": "dataclass",
             "fields": [["start", "Point"], ["stop", "Optional[Point]"], ["tags", "list[Color]"]]},
}
TYPES = kinds.TypeEnv(DECLS, globals())
M3_KINDS = ["Point", "Wrap", "Pair", "Box", "Color", "Mode", "Level", "Shape", "Line", "Optional[int]", "int | None",
            "tuple[int, bool]", "list[Point]", "Optional[Point]", "tuple[Color, list[Shape]]",
            "list[Optional[Mode]]"]


def m3_target(c: FnContract, py: runner.Fn, mdl: runner.Fn | None = None, pre: runner.Fn | None = None,
              note: str = "") -> Target:
    return Target(c, py, mdl or py, pre, globals(), pre_note=note, decls=DECLS)


# --- kinds ---------------------------------------------------------------------------


def test_parse_kinds() -> None:
    assert kinds.parse("int") == ("int",)
    assert kinds.parse("list[list[bool]]") == ("list", ("list", ("bool",)))
    assert kinds.parse("tuple[int, bool]") == ("tuple", (("int",), ("bool",)))
    assert kinds.parse("Optional[Point]") == ("opt", ("named", "Point"))
    assert kinds.parse("int | None") == kinds.parse("None | int") == kinds.parse("Optional[int]")
    assert kinds.parse("Union[int, None]") == ("opt", ("int",))
    for bad in ("None", "tuple[int, ...]", "int | bool", "list[int", "dict[int, int]"):
        assert kinds.parse(bad) is None or not kinds.supported(bad, TYPES), bad


def test_m3_kinds_supported() -> None:
    for k in M3_KINDS:
        assert kinds.supported(k, TYPES), (k, kinds.why_unsupported(k, TYPES))
    assert not kinds.supported("Point")  # no declaration
    assert "no Python class" in (kinds.why_unsupported("Point", kinds.TypeEnv(DECLS, {})) or "")
    # Without the module namespace (the synthetic precondition module), only the
    # declarations are checked.
    assert kinds.supported("Line", kinds.TypeEnv(DECLS, has_ns=False))
    bad_enum = {**DECLS, "Color": {"kind": "enum", "members": ["RED", "PURPLE"]}}
    assert "members" in (kinds.why_unsupported("Color", kinds.TypeEnv(bad_enum, globals())) or "")
    bad_union = {**DECLS, "Shape": {"kind": "union", "variants": ["Circle", "Color"]}}
    assert not kinds.supported("Shape", kinds.TypeEnv(bad_union, globals()))


def test_m3_strict_equality() -> None:
    def s(k: str, a: Any, b: Any) -> bool:
        return values.same(k, a, b, TYPES)

    assert s("Point", Point(1, 2), Point(1, 2))
    assert not s("Point", Point(1, 2), Point(2, 1))
    assert not s("Point", Point(1, 2), Point(True, 2))
    assert not s("Pair", Pair(1, True), Pair(1, 1))  # type: ignore[arg-type]
    assert not s("Pair", Pair(1, True), (1, True))
    assert s("Color", Color.RED, Color.RED) and not s("Color", Color.RED, Color.GREEN)
    assert not s("Color", Color.RED, 1)
    assert s("Mode", "fast", "fast") and not s("Mode", "fast", "slow")
    assert s("Optional[int]", None, None) and not s("Optional[int]", None, 0)
    assert not s("Optional[int]", 0, None) and not s("Optional[bool]", False, None)
    assert s("tuple[int, bool]", (1, True), (1, True))
    assert not s("tuple[int, bool]", (1, True), [1, True]) and not s("tuple[int, bool]", (1, True), (1, 1))
    assert s("Shape", Circle(1), Circle(1)) and not s("Shape", Circle(1), Square(1))
    box: Box = {"items": [1], "label": Color.RED}
    assert s("Box", box, {"items": [1], "label": Color.RED})
    assert not s("Box", box, {"items": [1], "label": Color.RED, "extra": 0})
    assert not s("Box", box, {"items": [True], "label": Color.RED})
    line = Line(Point(0, 0), None, [Color.BLUE])
    assert s("Line", line, Line(Point(0, 0), None, [Color.BLUE]))
    assert not s("Line", line, Line(Point(0, 0), Point(0, 0), [Color.BLUE]))


def test_m3_freeze() -> None:
    f = kinds.freeze
    assert f(True) != f(1)
    assert f(Pair(1, True)) != f((1, True))
    assert f(Point(1, 2)) != f(Square(1))
    assert hash(f(Line(Point(0, 0), None, [Color.RED]))) == hash(f(Line(Point(0, 0), None, [Color.RED])))
    assert f({"items": [1], "label": Color.RED}) == f({"label": Color.RED, "items": [1]})


# --- strategies ------------------------------------------------------------------------


def _collect_m3(kinds_: list[str], n: int = 200) -> list[tuple[Any, ...]]:
    seen: list[tuple[Any, ...]] = []

    @settings(settings.get_profile(runner.HYPOTHESIS_PROFILE), max_examples=n)
    @given(strategies.for_params(kinds_, TYPES))
    def collect(xs: tuple[Any, ...]) -> None:
        seen.append(xs)

    collect()
    return seen


def test_m3_strategies_build_real_values() -> None:
    rows = _collect_m3(["Point", "Pair", "Box", "Color", "Mode", "Shape", "Optional[int]", "tuple[int, bool]"])
    for p, pair, box, c, m, sh, o, t in rows:
        assert type(p) is Point and type(pair) is Pair and type(box) is dict
        assert set(box) == {"items", "label"} and type(box["items"]) is list and type(box["label"]) is Color
        assert type(c) is Color and m in ("fast", "slow") and type(sh) in (Circle, Square)
        assert o is None or type(o) is int
        assert type(t) is tuple and type(t[0]) is int and type(t[1]) is bool
    assert {r[3] for r in rows} == set(Color)
    assert {r[4] for r in rows} == {"fast", "slow"}
    assert {type(r[5]) for r in rows} == {Circle, Square}
    nones = sum(r[6] is None for r in rows)
    assert 0.2 * len(rows) < nones < len(rows), nones


def test_m3_nested_strategies() -> None:
    rows = _collect_m3(["list[Point]", "Optional[Point]", "Line", "tuple[Color, list[Shape]]"], 150)
    assert any(len(ps) >= 2 for ps, *_ in rows)
    assert all(type(p) is Point for ps, *_ in rows for p in ps)
    assert any(o is None for _, o, *_ in rows) and any(type(o) is Point for _, o, *_ in rows)
    for _, _, line, (c, shapes) in rows:
        assert type(line) is Line and type(line.start) is Point and type(line.tags) is list
        assert line.stop is None or type(line.stop) is Point
        assert type(c) is Color and all(type(s) in (Circle, Square) for s in shapes)


def test_m3_pins() -> None:
    assert strategies.pin_values("Optional[int]")[0] is None
    colors = strategies.pin_values("Color", TYPES)
    assert colors[0] is Color.RED and Color.BLUE in colors
    assert strategies.pin_values("Mode", TYPES) == ["fast", "slow"]
    boxes = strategies.pin_values("Box", TYPES)
    assert boxes[0] == {"items": [], "label": Color.RED}
    lines = strategies.pin_values("Line", TYPES)
    assert lines[0] == Line(Point(0, 0), None, [])
    shapes = strategies.pin_values("Shape", TYPES)
    assert shapes[:2] == [Circle(0), Square(0)]
    rows = strategies.pinned(["Box", "int"], TYPES)
    assert ({"items": [], "label": Color.RED}, 0) in rows
    # Unorderable elements are never sorted (Enum members have no `<`).
    assert len(strategies.pin_values("list[Color]", TYPES)) >= 4


def test_m3_finite_space_is_exhaustive() -> None:
    space = strategies.finite_space(["Color", "Optional[bool]", "Mode"], TYPES)
    assert space is not None
    got = list(space)
    assert len(got) == 3 * 3 * 2 and len({kinds.freeze(x) for x in got}) == len(got)
    assert strategies.finite_space(["Point"], TYPES) is None
    pairs = strategies.finite_space(["tuple[bool, Color]"], TYPES)
    assert pairs is not None and len(list(pairs)) == 6


# --- the checker with Python-level models -------------------------------------------------


def test_m3_contracts_evaluate_on_real_values() -> None:
    c = contract("swap", [("p", "Point")], "Point", ("p.x >= 0",), ("result.x == p.y and result.y == p.x",))
    v = run(m3_target(c, lambda p: Point(p.y, p.x), pre=lambda p: p.x >= 0))
    assert v.status == "PASSED", v.describe()
    c = contract("area", [("s", "Shape")], "int", (),
                 ("isinstance(s, Circle) ==> result == 3 * s.r * s.r", "result >= 0"))
    v = run(m3_target(c, lambda s: 3 * s.r * s.r if isinstance(s, Circle) else s.side * s.side))
    assert v.status == "PASSED", v.describe()
    c = contract("find", [("xs", "list[int]"), ("v", "int")], "Optional[int]", (),
                 ("result is None or xs[result] == v", "result is not None or v not in xs"))
    v = run(m3_target(c, lambda xs, v: xs.index(v) if v in xs else None))
    assert v.status == "PASSED", v.describe()
    c = contract("nxt", [("c", "Color")], "Color", ("c != Color.BLUE",), ("result != Color.RED",))
    v = run(m3_target(c, lambda c: Color.GREEN if c is Color.RED else Color.BLUE, pre=lambda c: c != Color.BLUE))
    assert v.status == "PASSED" and "exhaustive" in v.detail, v.describe()


def test_m3_ensures_false_on_record_result() -> None:
    c = contract("swap", [("p", "Point")], "Point", (), ("result.x <= result.y",))
    v = run(m3_target(c, lambda p: Point(p.y, p.x)))
    assert v.status == "ISSUE" and v.kind == "ensures false on the Python result", v.describe()


def test_m3_model_returning_wrong_variant_is_an_issue() -> None:
    c = contract("grow", [("s", "Shape")], "Shape")
    v = run(m3_target(c, lambda s: s, lambda s: Circle(s.side) if isinstance(s, Square) else s))
    assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()
    assert v.counterexample == {"s": Square(0)}


def test_m3_list_inside_record_mutation_is_an_issue() -> None:
    def sneaky(line: Line) -> int:
        line.tags.append(Color.RED)
        return len(line.tags)

    c = contract("n", [("line", "Line")], "int")
    v = run(m3_target(c, sneaky, lambda line: len(line.tags) + 1))
    assert v.status == "ISSUE" and v.kind == "argument mutated", v.describe()
    assert v.counterexample is not None and v.counterexample["line"].tags == []


def test_m3_typeddict_mutation_is_an_issue() -> None:
    def add_key(b: dict[str, Any]) -> int:
        b["seen"] = True
        return len(b["items"])

    c = contract("n", [("b", "Box")], "int")
    v = run(m3_target(c, add_key, lambda b: len(b["items"])))
    assert v.status == "ISSUE" and v.kind == "argument mutated", v.describe()

    def pop_item(b: dict[str, Any]) -> int:
        return b["items"].pop() if b["items"] else 0

    v = run(m3_target(c, pop_item, lambda b: b["items"][-1] if b["items"] else 0))
    assert v.status == "ISSUE" and v.kind == "argument mutated", v.describe()


def test_m3_python_result_kind_is_strict() -> None:
    # A Python function returning a NamedTuple-shaped plain tuple, or 1 for True
    # inside a record, is not the declared type.
    c = contract("flip", [("p", "Pair")], "Pair")
    v = run(m3_target(c, lambda p: (p.a, p.flag), lambda p: p))
    assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()
    c = contract("first", [("xs", "list[int]")], "Optional[int]")
    v = run(m3_target(c, lambda xs: xs[0] if xs else 0, lambda xs: xs[0] if xs else None))
    assert v.status == "ISSUE" and v.counterexample == {"xs": []}, v.describe()


# --- M3 kinds against real Dafny ------------------------------------------------------------
#
# The datatypes are spelled as lsc emits them: a record is a one-constructor
# datatype named after itself, an enum / Literal a datatype of nullary
# constructors, a union a datatype whose constructors are the variants (a
# variant class is never a standalone type: `Circle(1)` is `Shape.Circle(1)`),
# Optional the preamble's Option. A one-field record (`Wrap`) keeps its
# constructor only because the harness turns wrapper erasure off. A name
# Dafny reserves is escaped, as `lsc info` reports in `emittedNames`.

M3_PROGRAM = """
datatype Option<T> = None | Some(value: T)
datatype Point = Point(x: int, y: int)
datatype Pair = Pair(a: int, flag: bool)
datatype Color = RED | GREEN | BLUE
datatype Box = Box(items: seq<int>, label_: Color)  // `label` is reserved in Dafny
datatype Mode = fast | slow
datatype Level = high_prio | low  // Literal["high-prio", "low"]: lsc's identifier spelling
datatype Wrap = Wrap(v: int)
datatype Shape = Circle(r: int) | Square(side: int)
datatype Line = Line(start: Point, stop: Option<Point>, tags: seq<Color>)

function SwapOk(p: Point): Point { Point(p.y, p.x) }
function SwapBad(p: Point): Point { Point(p.x, p.y) }
function PreSwap(p: Point): bool { p.x >= 0 }
function PreSwapBad(p: Point): bool { p.x > 0 }

function FlipOk(p: Pair): Pair { Pair(-p.a, !p.flag) }
function FlipBad(p: Pair): Pair { Pair(p.a, !p.flag) }

function NextOk(c: Color): Color { match c case RED => Color.GREEN case GREEN => Color.BLUE case BLUE => Color.RED }
function NextBad(c: Color): Color { match c case RED => Color.GREEN case GREEN => Color.BLUE case BLUE => Color.BLUE }

function ToggleOk(m: Mode): Mode { if m.fast? then Mode.slow else Mode.fast }
function ToggleBad(m: Mode): Mode { Mode.fast }

function FindFrom(xs: seq<int>, v: int, i: nat): Option<int>
  decreases |xs| - i
{ if i >= |xs| then None else if xs[i] == v then Some(i) else FindFrom(xs, v, i + 1) }
function FindOk(xs: seq<int>, v: int): Option<int> { FindFrom(xs, v, 0) }
function FindBad(xs: seq<int>, v: int): Option<int>
{ match FindFrom(xs, v, 0) case None => Some(|xs|) case Some(i) => Some(i) }

function OrZeroOk(x: Option<int>): int { match x case None => 0 case Some(v) => v }
function OrZeroBad(x: Option<int>): int { match x case None => -1 case Some(v) => v }

function AreaOk(s: Shape): int { match s case Circle(r) => 3 * r * r case Square(side) => side * side }
function AreaBad(s: Shape): int { match s case Circle(r) => 3 * r * r case Square(side) => 3 * side * side }
function GrowOk(s: Shape): Shape
{ match s case Circle(r) => Shape.Circle(r + 1) case Square(side) => Shape.Square(side + 1) }
function GrowBad(s: Shape): Shape
{ match s case Circle(r) => Shape.Circle(r + 1) case Square(side) => Shape.Circle(side + 1) }
function UnitOk(n: int): Shape { if n > 0 then Shape.Circle(n) else Shape.Square(-n) }
function BumpOk(w: Wrap): Wrap { Wrap(w.v + 1) }

function MinMaxOk(a: int, b: int): (int, int) { if a <= b then (a, b) else (b, a) }
function MinMaxBad(a: int, b: int): (int, int) { if a <= b then (b, a) else (a, b) }

function Sum(xs: seq<int>): int { if |xs| == 0 then 0 else xs[0] + Sum(xs[1..]) }
function TotalOk(b: Box): int { Sum(b.items) }
function RelabelOk(b: Box, c: Color): Box { b.(label_ := c) }
function RelabelBad(b: Box, c: Color): Box { b }

function XsOk(ps: seq<Point>): seq<int> { seq(|ps|, i requires 0 <= i < |ps| => ps[i].x) }
function TipOk(l: Line): Option<Point> { l.stop }
function TipBad(l: Line): Option<Point> { if l.stop.None? then Some(l.start) else l.stop }
function TagsOk(l: Line): (Color, seq<Color>) { (if |l.tags| == 0 then Color.RED else l.tags[0], l.tags) }
"""


M3_NAMES = {"label": "label_"}  # the `emittedNames` lsc would report


@pytest.fixture(scope="module")
def m3_model(tmp_path_factory: pytest.TempPathFactory) -> Any:
    if not has_dafny():
        pytest.skip("dafny not on PATH")
    root = tmp_path_factory.mktemp("m3-model")
    name = "LscM3Test"
    model._translate_into(root / "e", root, model.dafny_version(), [(name, M3_PROGRAM)])
    return model._import(root / "e" / "out-py", name)


def m3_fn(mod: Any, dafny_name: str, kinds_: list[str], returns: str) -> runner.Fn:
    f = model.resolve(mod.default__, dafny_name)
    assert f is not None, dafny_name
    codec = values.Codec(TYPES, mod, M3_NAMES)
    for k in [*kinds_, returns]:
        codec.prepare(k)
    return values.adapt(f, kinds_, returns, codec)


@needs_dafny
@pytest.mark.parametrize("kind", M3_KINDS)
def test_m3_round_trip_through_dafny_values(m3_model: Any, kind: str) -> None:
    codec = values.Codec(TYPES, m3_model, M3_NAMES)
    codec.prepare(kind)

    @settings(settings.get_profile(runner.HYPOTHESIS_PROFILE), max_examples=60)
    @given(strategies.for_kind(kind, TYPES))
    def round_trip(v: Any) -> None:
        d = codec.to_dafny(kind, v)
        assert values.same(kind, codec.from_dafny(kind, d), v, TYPES), (v, d)

    round_trip()
    for v in strategies.pin_values(kind, TYPES):
        assert values.same(kind, codec.from_dafny(kind, codec.to_dafny(kind, v)), v, TYPES), v


@needs_dafny
def test_m3_dafny_representation(m3_model: Any) -> None:
    codec = values.Codec(TYPES, m3_model, M3_NAMES)
    m = m3_model
    assert codec.to_dafny("Point", Point(1, 2)) == m.Point_Point(1, 2)
    assert codec.to_dafny("Color", Color.GREEN) == m.Color_GREEN()
    assert codec.to_dafny("Mode", "slow") == m.Mode_slow()
    assert codec.to_dafny("Level", "high-prio") == m.Level_high__prio()
    assert codec.to_dafny("Shape", Square(4)) == m.Shape_Square(4)
    assert codec.to_dafny("Circle", Circle(4)) == m.Shape_Circle(4)  # an arm is a union value
    assert codec.to_dafny("Wrap", Wrap(4)) == m.Wrap_Wrap(4)
    assert codec.to_dafny("Optional[int]", None) == m.Option_None()
    assert codec.to_dafny("Optional[int]", 0) == m.Option_Some(0)
    assert codec.to_dafny("tuple[int, bool]", (1, False)) == (1, False)
    box = codec.to_dafny("Box", {"items": [1, 2], "label": Color.BLUE})
    assert isinstance(box, m.Box_Box) and list(box.items) == [1, 2] and box.label__ == m.Color_BLUE()
    # Model values of the wrong shape pass through for `same` to reject.
    assert codec.from_dafny("Point", m.Shape_Circle(1)) == m.Shape_Circle(1)
    assert codec.from_dafny("Optional[int]", 3) == 3
    assert values.same("Optional[int]", 3, codec.from_dafny("Optional[int]", m.Option_Some(3)), TYPES)
    assert codec.from_dafny("Shape", m.Shape_Square(2)) == Square(2)
    assert codec.from_dafny("Color", m.Color_BLUE()) is Color.BLUE


@needs_dafny
def test_m3_codec_reports_missing_datatypes(m3_model: Any) -> None:
    other = {**DECLS, "Point": {"kind": "record", "style": "dataclass", "fields": [["x", "int"], ["z", "int"]]}}
    with pytest.raises(values.CodecError, match="fields"):
        values.Codec(kinds.TypeEnv(other, globals()), m3_model).prepare("list[Point]")
    with pytest.raises(values.CodecError, match="no datatype"):
        values.Codec(kinds.TypeEnv({**DECLS, "Hue": DECLS["Color"]}, {**globals(), "Hue": Color}),
                     m3_model).prepare("Hue")
    lit = {**DECLS, "Mode": {"kind": "literal", "values": ["fast", "medium"]}}
    with pytest.raises(values.CodecError, match="medium"):
        values.Codec(kinds.TypeEnv(lit, globals()), m3_model).prepare("Mode")


def _py_next(c: Color) -> Color:
    return {Color.RED: Color.GREEN, Color.GREEN: Color.BLUE, Color.BLUE: Color.RED}[c]


def _py_grow(s: Shape) -> Shape:
    return Circle(s.r + 1) if isinstance(s, Circle) else Square(s.side + 1)


#: (python function, contract, Dafny function name suffix-less, ensures)
M3_CASES: dict[str, tuple[Callable[..., Any], list[tuple[str, str]], str, tuple[str, ...]]] = {
    "Swap": (lambda p: Point(p.y, p.x), [("p", "Point")], "Point", ("result.x == p.y",)),
    "Flip": (lambda p: Pair(-p.a, not p.flag), [("p", "Pair")], "Pair", ("result.flag != p.flag",)),
    "Next": (_py_next, [("c", "Color")], "Color", ("result != c",)),
    "Toggle": (lambda m: "slow" if m == "fast" else "fast", [("m", "Mode")], "Mode", ("result != m",)),
    "Find": (lambda xs, v: xs.index(v) if v in xs else None, [("xs", "list[int]"), ("v", "int")],
             "Optional[int]", ("result is None or xs[result] == v",)),
    "OrZero": (lambda x: 0 if x is None else x, [("x", "Optional[int]")], "int", ("x is None ==> result == 0",)),
    "Area": (lambda s: 3 * s.r * s.r if isinstance(s, Circle) else s.side * s.side, [("s", "Shape")], "int",
             ("result >= 0",)),
    "Grow": (_py_grow, [("s", "Shape")], "Shape", ("type(result) is type(s)",)),
    "MinMax": (lambda a, b: (min(a, b), max(a, b)), [("a", "int"), ("b", "int")], "tuple[int, int]",
               ("result[0] <= result[1]",)),
    "Relabel": (lambda b, c: {"items": list(b["items"]), "label": c}, [("b", "Box"), ("c", "Color")], "Box",
                ("result['label'] == c",)),
    "Tip": (lambda line: line.stop, [("line", "Line")], "Optional[Point]", ()),
}
M3_ONLY_OK: dict[str, tuple[Callable[..., Any], list[tuple[str, str]], str, tuple[str, ...]]] = {
    "Unit": (lambda n: Circle(n) if n > 0 else Square(-n), [("n", "int")], "Shape",
             ("isinstance(result, Circle) == (n > 0)",)),
    "Bump": (lambda w: Wrap(w.v + 1), [("w", "Wrap")], "Wrap", ("result.v > w.v",)),
    "Total": (lambda b: sum(b["items"]), [("b", "Box")], "int", ()),
    "Xs": (lambda ps: [p.x for p in ps], [("ps", "list[Point]")], "list[int]", ("len(result) == len(ps)",)),
    "Tags": (lambda line: (line.tags[0] if line.tags else Color.RED, list(line.tags)), [("line", "Line")],
             "tuple[Color, list[Color]]", ()),
}


@needs_dafny
@pytest.mark.parametrize("name", [*M3_CASES, *M3_ONLY_OK])
def test_m3_faithful_dafny_model_passes(m3_model: Any, name: str) -> None:
    py, params, returns, ens = {**M3_CASES, **M3_ONLY_OK}[name]
    c = contract(name, params, returns, (), ens)
    v = run(m3_target(c, py, m3_fn(m3_model, name + "Ok", [k for _, k in params], returns)))
    assert v.status == "PASSED", v.describe()


#: The minimal counterexample each deliberately wrong model must be reported with.
M3_EXPECTED: dict[str, Callable[[dict[str, Any]], bool]] = {
    "Swap": lambda x: x["p"].x != x["p"].y and abs(x["p"].x) + abs(x["p"].y) == 1,  # a field swapped
    "Flip": lambda x: x["p"].a != 0 and abs(x["p"].a) == 1,
    "Next": lambda x: x == {"c": Color.BLUE},  # the wrong enum constructor
    "Toggle": lambda x: x == {"m": "fast"},
    "Find": lambda x: x == {"xs": [], "v": 0},  # Some(len) where Python says None
    "OrZero": lambda x: x == {"x": None},
    "Area": lambda x: type(x["s"]) is Square and abs(x["s"].side) == 1,
    "Grow": lambda x: x == {"s": Square(0)},  # a union variant mapped wrong
    "MinMax": lambda x: x["a"] != x["b"] and abs(x["a"]) + abs(x["b"]) == 1,  # a tuple's elements swapped
    "Relabel": lambda x: x["b"]["label"] is not x["c"] and x["b"]["items"] == [],
    "Tip": lambda x: x["line"].stop is None and x["line"].tags == [],
}


@needs_dafny
@pytest.mark.parametrize("name", list(M3_CASES))
def test_m3_wrong_dafny_model_is_an_issue(m3_model: Any, name: str) -> None:
    py, params, returns, ens = M3_CASES[name]
    c = contract(name, params, returns, (), ens)
    v = run(m3_target(c, py, m3_fn(m3_model, name + "Bad", [k for _, k in params], returns)))
    assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()
    assert v.counterexample is not None and M3_EXPECTED[name](v.counterexample), v.describe()


@needs_dafny
def test_m3_precondition_agreement_through_dafny(m3_model: Any) -> None:
    c = contract("swap", [("p", "Point")], "Point", ("p.x >= 0",))
    ok = m3_fn(m3_model, "PreSwap", ["Point"], "bool")
    v = run(m3_target(c, lambda p: Point(p.y, p.x), m3_fn(m3_model, "SwapOk", ["Point"], "Point"), ok))
    assert v.status == "PASSED", v.describe()
    bad = m3_fn(m3_model, "PreSwapBad", ["Point"], "bool")
    v = run(m3_target(c, lambda p: Point(p.y, p.x), m3_fn(m3_model, "SwapOk", ["Point"], "Point"), bad))
    assert v.status == "ISSUE" and v.kind == "precondition disagreement", v.describe()
    assert v.counterexample == {"p": Point(0, 0)}


# --- M3 kinds end to end --------------------------------------------------------------------
#
# `m3_ok.py` has a faithful generated model; `m3_bad.dfy` breaks each function
# of `m3_bad.py` in one way. Both declare these types, which the frontend must
# report in `FnContract.decls`:

M3_FIXTURE_DECLS: dict[str, dict[str, Any]] = {
    "Point": {"kind": "record", "style": "dataclass", "fields": [["x", "int"], ["y", "int"]]},
    "Pair": {"kind": "record", "style": "namedtuple", "fields": [["a", "int"], ["flag", "bool"]]},
    "Color": {"kind": "enum", "members": ["RED", "GREEN", "BLUE"]},
    "Box": {"kind": "record", "style": "typeddict", "fields": [["items", "list[int]"], ["label", "Color"]]},
    "Mode": {"kind": "literal", "values": ["fast", "slow"]},
    "Circle": {"kind": "record", "style": "dataclass", "fields": [["r", "int"]]},
    "Square": {"kind": "record", "style": "dataclass", "fields": [["side", "int"]]},
    "Shape": {"kind": "union", "variants": ["Circle", "Square"]},
    "Path": {"kind": "record", "style": "dataclass",
             "fields": [["start", "Point"], ["hops", "list[Point]"], ["end", "Optional[Point]"]]},
    "Literal_on_off": {"kind": "literal", "values": ["on", "off"]},  # an inline Literal
}
@needs_dafny
def test_m3_fixture_passes(cache: Path) -> None:
    verdicts = check(FIXTURES / "m3_ok.py", cache)
    assert len(verdicts) == 20
    for v in verdicts.values():
        assert v.status == "PASSED", v.describe()
        assert "not checked" not in v.detail, v.describe()  # precondition agreement included


def _shown(v: Any) -> Any:
    """A fixture value (built from the fixture module's own classes) in plain
    terms: an enum member is its name, a record ``(class name, *fields)``."""
    if isinstance(v, enum.Enum):
        return v.name
    if isinstance(v, dict):
        return {k: _shown(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_shown(x) for x in v]
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return (type(v).__name__, *(_shown(getattr(v, f.name)) for f in dataclasses.fields(v)))
    if isinstance(v, tuple) and type(v) is not tuple:
        return (type(v).__name__, *(_shown(x) for x in v))
    return v


def _optional_end_ignored(x: dict[str, Any]) -> bool:
    _, start, hops, end = x["p"]
    return hops == [] and end is not None and end != start and sum(map(abs, (*start[1:], *end[1:]))) == 1


#: Each wrong model's expected minimal counterexample (shown with `_shown`).
M3_BAD: dict[str, Callable[[dict[str, Any]], bool]] = {
    "swap": lambda x: x == {"p": ("Point", 0, 1)},  # a record field swapped
    "flip": lambda x: x == {"p": ("Pair", 1, False)},
    "next_color": lambda x: x == {"c": "BLUE"},  # the wrong enum constructor
    "toggle": lambda x: x == {"m": "slow"},  # the wrong Literal value
    "grow": lambda x: x == {"s": ("Square", 0)},  # a union variant mapped wrong
    "find": lambda x: x == {"xs": [], "v": 0},  # Some where Python says None
    "or_zero": lambda x: x == {"x": None},
    "minmax": lambda x: x == {"a": 0, "b": 1},  # a tuple's elements swapped
    "relabel": lambda x: x == {"b": {"items": [], "label": "RED"}, "c": "GREEN"},
    "last_stop": _optional_end_ignored,
}


@needs_dafny
def test_m3_wrong_models_are_issues(cache: Path) -> None:
    verdicts = check(FIXTURES / "m3_bad.py", cache)
    assert set(verdicts) == set(M3_BAD)
    for name, expected in M3_BAD.items():
        v = verdicts[name]
        assert v.status == "ISSUE" and v.kind == "result mismatch", v.describe()
        assert v.counterexample is not None
        assert expected({k: _shown(x) for k, x in v.counterexample.items()}), v.describe()


@needs_dafny
def test_m3_mutating_a_list_inside_a_record_is_an_issue(cache: Path) -> None:

    def last_stop(p: Any) -> Any:
        if p.end is not None:
            return p.end
        if p.hops:
            return p.hops.pop()  # frozen dataclass, mutable field
        return p.start

    def relabel(b: dict[str, Any], c: Any) -> dict[str, Any]:
        b["label"] = c
        return b

    verdicts = check(FIXTURES / "m3_ok.py", cache, python_overrides={"last_stop": last_stop, "relabel": relabel})
    for name in ("last_stop", "relabel"):
        v = verdicts[name]
        assert v.status == "ISSUE" and v.kind == "argument mutated", v.describe()


@needs_dafny
def test_m3_precondition_agreement_on_records(cache: Path) -> None:
    # relabel requires a non-empty `items`; a Dafny reading that ignores the
    # TypedDict's list must be caught on the empty one.
    v = check(FIXTURES / "m3_ok.py", cache, dafny_pre_overrides={"relabel": lambda b, c: True})["relabel"]
    assert v.status == "ISSUE" and v.kind == "precondition disagreement", v.describe()
    assert v.counterexample is not None and v.counterexample["b"]["items"] == []


@needs_dafny
def test_m3_without_decls_is_not_checked_with_reason(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = contracts.load

    def load(p: str | Path) -> dict[str, FnContract]:
        return {n: dataclasses.replace(c, decls={}) for n, c in real(p).items()}

    monkeypatch.setattr(contracts, "load", load)
    verdicts = check(FIXTURES / "m3_ok.py", cache)
    v = verdicts["swap"]
    assert v.status == "NOT CHECKED" and "no declaration for type 'Point'" in v.detail, v.describe()
    assert verdicts["minmax"].status == "PASSED", verdicts["minmax"].describe()  # no user types


def test_m3_frontend_reports_decls() -> None:
    cons = contracts.load(FIXTURES / "m3_ok.py")
    decls = kinds.contract_decls(cons["hop_count"])
    for name in ("Point", "Path"):
        assert decls.get(name) == M3_FIXTURE_DECLS[name], name
    decls = kinds.contract_decls(cons["relabel"])
    for name in ("Box", "Color"):
        assert decls.get(name) == M3_FIXTURE_DECLS[name], name
    for fn, names in (("flip", ["Pair"]), ("toggle", ["Mode"]), ("grow", ["Shape", "Circle", "Square"]),
                      ("power", ["Literal_on_off"])):
        decls = kinds.contract_decls(cons[fn])
        for name in names:
            assert decls.get(name) == M3_FIXTURE_DECLS[name], (fn, name)


@needs_dafny
def test_m3_recursive_records_with_postponed_annotations(tmp_path: Path, cache: Path) -> None:
    # `from __future__ import annotations` makes `dataclass` look its module up
    # in sys.modules while the class is created; recursive types need depth
    # limits to generate.
    src = tmp_path / "recursive.py"
    src.write_text(
        "from __future__ import annotations\n\n"
        "from dataclasses import dataclass\n"
        "from typing import Optional\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Node:\n"
        "    val: int\n"
        "    rest: Optional[Node]\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Tree:\n"
        "    val: int\n"
        "    kids: list[Tree]\n\n\n"
        "def second(n: Node) -> int:\n"
        "    if n.rest is None:\n"
        "        return n.val\n"
        "    return n.rest.val\n\n\n"
        "def root(t: Tree) -> int:\n"
        "    return t.val + len(t.kids)\n"
    )
    verdicts = check(src, cache)
    assert set(verdicts) == {"second", "root"}
    for v in verdicts.values():
        assert v.status == "PASSED", v.describe()


@needs_dafny
def test_m3_model_without_the_datatype_is_not_checked(tmp_path: Path, cache: Path) -> None:
    # A model whose datatypes do not match the declarations cannot be compared:
    # NOT CHECKED with the reason, never a pass.
    src = tmp_path / "renamed.py"
    src.write_text(
        "from dataclasses import dataclass\n\n\n"
        "@dataclass(frozen=True)\n"
        "class Point:\n"
        "    x: int\n"
        "    y: int\n\n\n"
        "def swap(p: Point) -> Point:\n"
        "    return Point(p.y, p.x)\n\n\n"
        "def plain(n: int) -> int:\n"
        "    return n\n"
    )
    (tmp_path / "renamed.dfy").write_text(
        "datatype Option<T> = None | Some(value: T)\n\n"
        "datatype Pt = Pt(x: int, y: int)\n\n"
        "function swap(p: Pt): Pt\n{\n  Pt(p.y, p.x)\n}\n\n"
        "function plain(n: int): int\n{\n  n\n}\n"
    )
    verdicts = check(src, cache)
    v = verdicts["swap"]
    assert v.status == "NOT CHECKED" and "no datatype 'Point'" in v.detail, v.describe()
    assert verdicts["plain"].status == "PASSED", verdicts["plain"].describe()


def test_timeout_is_never_raised_inside_a_gc_callback() -> None:
    """An alarm landing in a gc callback (Hypothesis registers one) must not
    raise there: Python would report it as unraisable, which pytest fails the
    test on. The repeating alarm raises later, back in the code under test."""
    import gc

    from lemmascript_python.difftest.runner import _time_limit, _Timeout

    lost: list[object] = []

    def slow_callback(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            time.sleep(0.01)

    old_hook = sys.unraisablehook
    sys.unraisablehook = lambda u: lost.append(u.exc_value)
    gc.callbacks.append(slow_callback)
    try:
        with pytest.raises(_Timeout):
            with _time_limit(0.05):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:  # bounded, so a regression fails instead of hanging
                    gc.collect()
                    time.sleep(0.005)
    finally:
        gc.callbacks.remove(slow_callback)
        sys.unraisablehook = old_hook
    assert lost == []
