# Changelog (Python frontend fork)

One entry per upstream sync and per milestone.

## Unreleased

- **M3:** records, enums, `Literal` types, unions of frozen dataclasses with `match`, `Optional`, and tuples. See `SUBSET_PYTHON.md` for the exact subset.
  - **Records:** frozen dataclasses, NamedTuples and total TypedDicts are record datatypes. They support positional and keyword construction, field reads, `dataclasses.replace`, and structural `==`.
  - **Enums and `Literal`:** a plain `Enum` and `Literal["a", "b"]` are string unions of member names and values. `match` lowers to a `switch`, and `==`, `is` and `in` compare constructors.
  - **Unions:** `Shape = Circle | Square` is a discriminated union on a synthetic class tag. `isinstance` tests the tag, and `match` supports class patterns with captures, `|` and `case _`. An arm is never a standalone type, so Dafny never sees two constructors named `Circle`.
  - **`Optional`:** `None` is the `undefined` sentinel, and `is None` / `is not None` narrow wherever the engine narrows. A narrowing ends at any assignment or assigning loop. `== None` and truthiness of `Optional[int]` are rejected.
  - **Tuples:** fixed-arity tuples stay tuples, also when homogeneous. Literal indexing and unpacking into new names are supported.
  - **Lists:** a list index that may be negative now counts from the end, as in Python (`xs[i - 1]` at `i == 0` is the last element). `x = xs.pop()` and a bare `xs.pop()` must be proven to run on a non-empty list.
  - **Must return:** a `match` returns on every path only if a case always matches and every case returns, because Python falls through silently.
  - **Contracts API:** kinds use Python annotation syntax, and `FnContract.decls` describes the user types for the differential harness.
  - **Examples:** `rate_limiter` (hono-rate-limiter's `admit`), `traffic_light`, `shapes` and `find_index`.
  - **Differential harness:** compares records, enums, `Literal` values, unions, `Optional` and tuples strictly (an enum member equals only itself, a record only the same class, a bool never an int), generates real Python values for each, and translates with `--optimize-erasable-datatype-wrapper:false` so one-field records keep their shape. It found that the first `traffic_light.run` recursed `n // 4` deep and raised `RecursionError` at about `n = 4000`; `run` is now a loop.
  - **Engine hooks:** a ghost `let` can carry a structured `type`. A tuple Ty is threaded as the expected type of lets, assignments, arguments, fields and ghost lets, which TS never needed because it folds homogeneous tuples into arrays. A `let` initialised with `None` declares its `Option` type, which regenerates two lines of `examples/forContinue`.
  - **Soundness review:** an adversarial review of M3 found 6 problems, all fixed, with regression tests in `python/tests/test_review_m3.py`. Two gave a "verified" result that Python contradicts: `pop()` on a list of optionals, now an ordinary checked read of the last element plus a slice, and a `match` capture rebinding the list a loop iterates. Four were accepted and then failed later: `pop()` into an `Optional`, a `case _` before other cases (a file CPython refuses to compile is now rejected), a tuple expected type leaking into conditions, and `Literal` values named `None` or `Some`. Fixing them found one more unsound case: a list element read into an `Optional` local used JavaScript's unchecked index (`None` instead of `IndexError`), and is now checked.
- **Upstream sync:** based on LemmaScript v0.6.17 (`111dd61`), up from v0.6.5 (`ffc07fc`). Catalog of the 317 upstream commits and what each means for us: `UPSTREAM_SYNC_v0.6.17.md`.
  - **Engine hooks re-implemented** on the new engine, not rebased: the floored `floordiv`/`floormod` ops (now also counted in upstream's arithmetic sets) and the external-frontend envelope (`runFile` split around upstream's per-batch `SourceProjects`, `RawSpec` at the new spec sites).
  - **Raw IR envelope version 2.** Upstream Raw IR now carries structured `Ty` objects (PR #415), and the hook requires them: every param, return, declared `let` and typed lambda has `type`/`returnTy` next to its type text. Version 1 envelopes are rejected with a regeneration hint.
  - **Adapted to new engine contracts:** `list(xs)` and `[x for x in xs]` carry `freshClone`, so upstream's live-alias check accepts copies that are then modified. No binding shadows another: comprehension and quantifier variables named like a module function (or, in code, like any local) are renamed (`f` → `f2`), and a ghost may no longer redeclare a name still bound in the model or be a loop variable.
  - **Inherited:** calls in `and`/`or`/conditional expressions run only in the branch that needs them (de8698c), so that limitation is gone; the live-alias mutation check as a second guard on aliasing (its one conservative case, `for x in grid[i]` modifying `grid`, is documented); for-of counters minted by resolve; hardened additions-only checks; `Option` declared for local optionals; `parseSpecType`. Goldens and examples regenerated byte-identical, and every example still verifies.
  - **Fixed along the way:** the reserved-name list missed preamble helpers added upstream; a spec comprehension over a ghost function crashed the extractor.
- **M2:** lists, `while`/`for` loops with invariants, recursion with `decreases`, comprehensions, `all`/`any`, and quantifiers in specs. The fresh-local rule keeps list aliasing unobservable. Examples: `binary_search`, `array_sum`, `has_duplicate`, `keep_positive`, and `prune_window` from hono-rate-limiter. The differential harness now handles lists, bounded quantifiers and argument mutation.
- **Soundness reviews:** adversarial reviews of M1 and M2 found 15 ways to get a "verified" result that Python contradicts. All are fixed, with regression tests in `python/tests/test_review_m1.py` and `test_review_m2.py`.
- **M1:** Python frontend for `int`/`bool` functions with `#@ requires`/`ensures`, end to end (gen → check → differential).
- **Fork-only engine patches**, carried on each upstream sync and marked `HOOK(external-frontend)` in `tools/src`:
  - external-frontend Raw IR envelope and the `frontends` config key;
  - pre-parsed spec expressions;
  - `floordiv`/`floormod` ops;
  - `equality: "structural"` envelope directive;
  - structured ghost-let types, tuple expected-type threading, typed `None` lets (M3).
- **Upstream sync:** based on LemmaScript v0.6.5 (`ffc07fc`). This is a version bump plus `context7.json`, with no engine changes. It was previously based on v0.6.4 (`4b77a79`).
