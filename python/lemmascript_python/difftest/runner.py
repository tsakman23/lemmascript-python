"""Per-function differential checks and verdicts.

For each input the checks are, in order:

1. **precondition agreement** — the Python reading of ``requires`` (evaluated
   on the real values, with the module's globals in scope) must equal the
   Dafny reading (``lsc_pre_<f>`` compiled from the generated Dafny). This
   check is skipped, and the verdict says so, when ``requires`` quantifies:
   ``forall`` / ``exists`` have no executable Dafny reading to compile;
2. if the precondition holds: the original Python function must not raise
   (any ``BaseException``, ``SystemExit`` included, is a finding) or mutate its
   arguments (it is called on deep copies, compared afterwards, lists inside
   frozen records included), the compiled model must return the same value
   of the same kind (``kinds.same``: recursively through lists, tuples,
   optionals and records; an enum member only equals itself, ``None`` only
   ``None``, a ``bool`` never an ``int``), and every ``ensures`` must hold on
   the *Python* result.

Inputs are real Python values (records are the module's own classes, see
``strategies``); a ``values.Codec`` carries them to the translated Dafny
datatypes and the model's result back.

Contracts are evaluated with ``specs_eval`` from their source text, which
enumerates bounded quantifiers; a quantifier with no bound makes the function
NOT CHECKED, and an input whose quantifier domain is too large is skipped.

A function PASSES only if every check holds on every input and at least
``min_accepted`` distinct inputs satisfied the precondition; otherwise it is
NOT CHECKED. Any failed check is an ISSUE with Hypothesis' shrunk input.
"""
from __future__ import annotations

import _weakrefset
import copy
import gc
import hashlib
import importlib.util
import signal
import sys
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import CodeType, FrameType, ModuleType
from typing import Any, Literal

from hypothesis import HealthCheck, Phase, given, seed, settings

from lemmascript_python import contracts as contracts_mod
from lemmascript_python.contracts import FnContract
from lemmascript_python.difftest import model as model_mod
from lemmascript_python.difftest import strategies, values
from lemmascript_python.difftest.kinds import TypeEnv, contract_decls
from lemmascript_python.difftest.specs_eval import Unbounded, compile_spec
from lemmascript_python.errors import UnsupportedError

HYPOTHESIS_PROFILE = "lemmascript-difftest"
settings.register_profile(
    HYPOTHESIS_PROFILE,
    derandomize=True,
    database=None,
    deadline=None,
    report_multiple_bugs=False,
    suppress_health_check=list(HealthCheck),
    phases=[Phase.explicit, Phase.generate, Phase.shrink],
    print_blob=False,
)

Status = Literal["PASSED", "ISSUE", "NOT CHECKED"]
Fn = Callable[..., Any]


@dataclass
class Config:
    max_examples: int = 300
    min_accepted: int = 50
    cache_dir: Path | None = None
    #: Wall-clock limit (seconds) for one input's evaluation; None disables it.
    #: An input that runs out of time is skipped, not counted as accepted.
    call_timeout: float | None = 5.0
    #: Replace the compiled Dafny-side precondition of a function (testing).
    dafny_pre_overrides: Mapping[str, Fn] = field(default_factory=dict)
    #: Replace the compiled model of a function (testing). Overrides take and
    #: return Python values (lists, not ``_dafny.Seq``).
    model_overrides: Mapping[str, Fn] = field(default_factory=dict)
    #: Further searches, each with its own fixed seed, while fewer than
    #: ``min_accepted`` distinct inputs have been accepted.
    extra_rounds: int = 2
    #: Replace the Python function under test (testing).
    python_overrides: Mapping[str, Fn] = field(default_factory=dict)


@dataclass
class Verdict:
    function: str
    status: Status
    #: For ISSUE, the kind of finding (e.g. "result mismatch"); else "".
    kind: str = ""
    detail: str = ""
    counterexample: dict[str, Any] | None = None
    python_result: Any = None
    model_result: Any = None
    accepted: int = 0
    tried: int = 0

    def describe(self) -> str:
        s = f"{self.function}: {self.status}"
        if self.kind:
            s += f" [{self.kind}]"
        if self.counterexample is not None:
            s += " at " + ", ".join(f"{k}={v!r}" for k, v in self.counterexample.items())
        if self.detail:
            s += f" — {self.detail}"
        return s


@dataclass
class Target:
    """Everything one function's check needs, injected so tests can swap parts.

    ``model_fn`` and ``dafny_pre`` take and return Python values (see
    ``values.adapt``). ``dafny_pre`` is None when precondition agreement is not
    checked; ``pre_note`` then says why, in the verdict. ``decls`` describes
    the user types the kinds name (default: the contract's own ``decls``);
    their classes are looked up in ``globals``.
    """
    contract: FnContract
    python_fn: Fn
    model_fn: Fn
    dafny_pre: Fn | None
    globals: dict[str, Any]
    pre_note: str = ""
    decls: Mapping[str, Mapping[str, Any]] | None = None

    def types(self) -> TypeEnv:
        return TypeEnv(self.decls if self.decls is not None else contract_decls(self.contract), self.globals)


class _Finding(Exception):
    def __init__(self, kind: str, xs: tuple[Any, ...], detail: str,
                 python_result: Any = None, model_result: Any = None) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind, self.xs, self.detail = kind, xs, detail
        self.python_result, self.model_result = python_result, model_result


class _Timeout(BaseException):
    """Raised by SIGALRM; a BaseException so user code's `except Exception` can't eat it."""


def _raise_would_be_lost(frame: FrameType | None) -> bool:
    """True when the alarm interrupted a gc callback, a finaliser, a weakref
    callback or the unraisable hook.

    An exception raised there never reaches the code under test: Python
    reports it through ``sys.unraisablehook`` (which pytest turns into a test
    failure) and carries on. The repeating alarm fires again shortly, back in
    ordinary code. (The verified subset has no finalisers or weakrefs of its
    own; these come from Hypothesis, pytest and the standard library.)
    """
    callbacks = {cb.__code__ for cb in gc.callbacks if hasattr(cb, "__code__")}
    while frame is not None:
        code = frame.f_code
        if (code in callbacks or code.co_name in ("__del__", "unraisable_hook")
                or code.co_filename in _WEAKREF_FILES):
            return True
        frame = frame.f_back
    return False


#: Weakref callbacks (WeakValueDictionary, WeakKeyDictionary, WeakSet,
#: finalize) live in these files.
_WEAKREF_FILES = frozenset(m.__file__ for m in (weakref, _weakrefset) if m.__file__)


@contextmanager
def _time_limit(seconds: float | None) -> Iterator[None]:
    if (seconds is None or not hasattr(signal, "setitimer")
            or threading.current_thread() is not threading.main_thread()):
        yield
        return

    armed = [True]

    def on_alarm(signum: int, frame: FrameType | None) -> None:
        if armed[0] and not _raise_would_be_lost(frame):
            raise _Timeout()

    old = signal.signal(signal.SIGALRM, on_alarm)
    # The alarm repeats until disarmed: one swallowed by user code's
    # `except BaseException`, or skipped inside a gc callback or finaliser
    # (see `_raise_would_be_lost`), must not let the input run unbounded.
    signal.setitimer(signal.ITIMER_REAL, seconds, min(seconds, 0.05))
    try:
        yield
    finally:
        armed[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _exc(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


Clause = tuple[str, Callable[[dict[str, Any]], Any]]


def _eval_code(code: CodeType) -> Callable[[dict[str, Any]], Any]:
    return lambda env: eval(code, env)  # noqa: S307 - the module's own contract


def clauses(c: FnContract) -> tuple[list[Clause], list[Clause]]:
    """(requires, ensures) as evaluators; raises ``Unbounded``.

    From the spec source when the contract carries it (bounded quantifiers are
    enumerated), else from the plain-Python strings (no quantifiers).
    """
    if c.requires_src or c.ensures_src:
        return ([(t, compile_spec(t, ln).evaluate) for t, ln in c.requires_src],
                [(t, compile_spec(t, ln).evaluate) for t, ln in c.ensures_src])
    return ([(r, _eval_code(compile(r, f"<requires of {c.name}>", "eval"))) for r in c.requires],
            [(e, _eval_code(compile(e, f"<ensures of {c.name}>", "eval"))) for e in c.ensures])


class _Checker:
    def __init__(self, t: Target) -> None:
        self.t = t
        c = t.contract
        self.names = [n for n, _ in c.params]
        self.kinds = [k for _, k in c.params]
        self.types = t.types()
        self.requires, self.ensures = clauses(c)
        self.accepted: set[Any] = set()
        self.tried: set[Any] = set()
        self.timeouts = 0
        self.unbounded = 0
        self.unbounded_msg = ""

    def run(self, xs: tuple[Any, ...], timeout: float | None) -> None:
        key = values.freeze(xs)
        try:
            with _time_limit(timeout):
                ok = self.evaluate(xs)
        except _Timeout:
            self.timeouts += 1
            return
        except Unbounded as e:
            self.unbounded += 1
            self.unbounded_msg = self.unbounded_msg or str(e)
            return
        self.tried.add(key)
        if ok:
            self.accepted.add(key)

    def env(self, xs: tuple[Any, ...]) -> dict[str, Any]:
        env = dict(self.t.globals)
        # Copies: a contract that calls module code must not disturb the input.
        env.update(zip(self.names, copy.deepcopy(xs)))
        return env

    def evaluate(self, xs: tuple[Any, ...]) -> bool:
        """True if the precondition held and every check passed; raises _Finding."""
        t, c = self.t, self.t.contract
        env = self.env(xs)
        py_pre = True
        for text, ev in self.requires:
            try:
                held = bool(ev(env))
            except (Unbounded, _Timeout):
                raise
            except BaseException as e:
                raise _Finding("requires raised", xs, f"`{text}` raised {_exc(e)}") from None
            if not held:
                py_pre = False
                break
        if t.dafny_pre is not None:
            try:
                d_pre = t.dafny_pre(*copy.deepcopy(xs))
            except _Timeout:
                raise
            except BaseException as e:  # SystemExit, KeyboardInterrupt, ... are findings too
                raise _Finding("model precondition raised", xs, _exc(e)) from None
            if not isinstance(d_pre, bool) or d_pre != py_pre:
                raise _Finding("precondition disagreement", xs,
                               f"Python reads requires as {py_pre}, the Dafny model as {d_pre!r}")
        if not py_pre:
            return False
        args = copy.deepcopy(xs)
        try:
            r = t.python_fn(*args)
        except _Timeout:
            raise
        except BaseException as e:  # SystemExit, KeyboardInterrupt, ... are findings too
            raise _Finding("python raised", xs, f"{c.name} raised {_exc(e)}") from None
        changed = [n for n, k, before, after in zip(self.names, self.kinds, xs, args)
                   if not values.same(k, before, after, self.types)]
        if changed:
            after = ", ".join(f"{n}={a!r}" for n, a in zip(self.names, args) if n in changed)
            raise _Finding("argument mutated", xs, f"{c.name} changed its argument(s): {after} after the call", r)
        try:
            m = t.model_fn(*copy.deepcopy(xs))
        except _Timeout:
            raise
        except BaseException as e:  # SystemExit, KeyboardInterrupt, ... are findings too
            raise _Finding("model raised", xs, _exc(e), python_result=r) from None
        if not values.same(c.returns, r, m, self.types):
            raise _Finding("result mismatch", xs,
                           f"Python returned {r!r} ({type(r).__name__}), "
                           f"the model {m!r} ({type(m).__name__})", r, m)
        env["result"] = r
        for text, ev in self.ensures:
            try:
                held = bool(ev(env))
            except (Unbounded, _Timeout):
                raise
            except BaseException as e:
                raise _Finding("ensures raised", xs, f"`{text}` raised {_exc(e)}", r, m) from None
            if not held:
                raise _Finding("ensures false on the Python result", xs,
                               f"ensures `{text}` is false (result = {r!r})", r, m)
        return True


def check_function(t: Target, cfg: Config) -> Verdict:
    c = t.contract
    kinds = [k for _, k in c.params]
    if c.unevaluable and not (c.requires_src or c.ensures_src):
        return Verdict(c.name, "NOT CHECKED", "", "contract uses a quantifier with no executable reading")
    try:
        ch = _Checker(t)
    except Unbounded as e:
        return Verdict(c.name, "NOT CHECKED", "", str(e))
    space = strategies.finite_space(kinds, ch.types)
    need = cfg.min_accepted
    try:
        if space is not None:
            for xs in space:
                ch.run(xs, cfg.call_timeout)
            need = 1  # every input was tried
        else:
            def body(xs: tuple[Any, ...]) -> None:
                ch.run(xs, cfg.call_timeout)

            # Pinned edge tuples run after the search, not as @example: Hypothesis
            # never shrinks an explicit example, and a failure the search also
            # finds is better reported shrunk.
            for rnd in range(1 + cfg.extra_rounds):
                test: Any = given(strategies.for_params(kinds, ch.types))(body)
                test = settings(settings.get_profile(HYPOTHESIS_PROFILE), max_examples=cfg.max_examples)(test)
                if rnd:
                    # Another fixed seed (it takes precedence over derandomize):
                    # new inputs, still the same ones on every run.
                    test = seed(rnd)(test)
                test()
                if rnd == 0:
                    for xs in strategies.pinned(kinds, ch.types):
                        ch.run(xs, cfg.call_timeout)
                if len(ch.accepted) >= need:
                    break
    except _Finding as f:
        return Verdict(c.name, "ISSUE", f.kind, f.detail, dict(zip(ch.names, f.xs)),
                       f.python_result, f.model_result, len(ch.accepted), len(ch.tried))
    except Exception as e:  # a harness or Hypothesis failure: never a pass
        return Verdict(c.name, "NOT CHECKED", "", f"harness error: {_exc(e)}",
                       accepted=len(ch.accepted), tried=len(ch.tried))
    acc, tried = len(ch.accepted), len(ch.tried)
    note = f"; {ch.timeouts} input(s) skipped after {cfg.call_timeout}s" if ch.timeouts else ""
    if ch.unbounded:
        note += f"; {ch.unbounded} input(s) skipped: {ch.unbounded_msg}"
    if t.pre_note:
        note += f"; {t.pre_note}"
    if acc < need:
        return Verdict(c.name, "NOT CHECKED", "",
                       f"only {acc} of {tried} distinct inputs accepted by the precondition "
                       f"(need {need}){note}", accepted=acc, tried=tried)
    how = "exhaustive" if space is not None else "sampled"
    return Verdict(c.name, "PASSED", "", f"{acc} of {tried} distinct inputs accepted ({how}){note}",
                   accepted=acc, tried=tried)


def _load_python(path: Path) -> ModuleType:
    name = "lsc_difftest_src_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    # Registered first, as a normal import would: `dataclass` (with postponed
    # annotations) and `typing.get_type_hints` look the module up by name.
    sys.modules[name] = mod
    saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # leave the source tree alone
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = saved
    return mod


def _not_checked(cons: Mapping[str, FnContract] | Sequence[str], reason: str) -> list[Verdict]:
    return [Verdict(n, "NOT CHECKED", "", reason) for n in cons]


def check_file(path: str | Path, cfg: Config | None = None) -> list[Verdict]:
    cfg = cfg or Config()
    src = Path(path).resolve()
    try:
        cons = contracts_mod.load(src)
    except (UnsupportedError, SyntaxError, OSError) as e:
        return [Verdict(src.name, "NOT CHECKED", "", f"cannot read contracts: {e}")]
    if not cons:
        return []
    try:
        built = model_mod.build(src, cache_dir=cfg.cache_dir, cons=cons)
    except model_mod.BuildError as e:
        return _not_checked(cons, f"model build failed: {e}")
    try:
        pymod = _load_python(src)
    except Exception as e:
        return _not_checked(cons, f"importing the Python module failed: {_exc(e)}")

    out: list[Verdict] = []
    for name, c in cons.items():
        kinds = [k for _, k in c.params]
        types = TypeEnv(contract_decls(c), vars(pymod))
        why = [w for k in [*kinds, c.returns] if (w := values.why_unsupported(k, types)) is not None]
        if why:
            out.append(Verdict(name, "NOT CHECKED", "",
                               f"unsupported kinds (params {kinds}, returns {c.returns!r}): {'; '.join(why)}"))
            continue
        py_fn = cfg.python_overrides.get(name) or getattr(pymod, name, None)
        if not callable(py_fn):
            out.append(Verdict(name, "NOT CHECKED", "", f"the Python module has no function {name}"))
            continue
        pre_fn: Fn | None = None
        pre_note = ""
        try:
            if name in cfg.model_overrides:
                model_fn = cfg.model_overrides[name]
            else:
                codec = values.Codec(types, built.model_module, built.emitted)
                for k in [*kinds, c.returns]:
                    codec.prepare(k)
                model_fn = values.adapt(built.model_fn(name), kinds, c.returns, codec)
            if name in cfg.dafny_pre_overrides:
                pre_fn = cfg.dafny_pre_overrides[name]
            elif model_mod.requires_quantified(c):
                pre_note = "precondition agreement not checked: quantified requires"
            elif built.pre_error is not None:
                pre_note = f"precondition agreement not checked: {built.pre_error}"
            else:
                pre_codec = values.Codec(types, built.pre_module, built.emitted)
                try:
                    for k in kinds:
                        pre_codec.prepare(k)
                    pre_fn = values.adapt(built.pre_fn(name), kinds, "bool", pre_codec)
                except values.CodecError as e:
                    pre_note = f"precondition agreement not checked: {e}"
        except LookupError as e:  # values.CodecError included
            out.append(Verdict(name, "NOT CHECKED", "", str(e)))
            continue
        out.append(check_function(Target(c, py_fn, model_fn, pre_fn, vars(pymod), pre_note), cfg))
    return out
