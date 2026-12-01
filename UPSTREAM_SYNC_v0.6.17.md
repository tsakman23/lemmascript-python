# Upstream sync catalog: v0.6.5 (`ffc07fc`) → v0.6.17 (`111dd61`)

This catalog covers what changed in midspiral/LemmaScript over 317 commits (v0.6.6 to v0.6.17) that matters to the Python frontend (`python/`) and its `HOOK(external-frontend)` engine patches. It is a working checklist. Verdicts:

- **must adapt now**: the port or the frontend breaks, or meaning changes, without the change.
- **port/mirror (Mx)**: a new upstream feature to mirror in a milestone. M3 is records/enums/match/Optional/tuples, M4 dict/set/str, M5 cross-module/extern, M6 docs/parity.
- **inherit for free**: we get it with no work. A golden refresh may still be needed.
- **check for semantic impact**: probably fine, but needs a test before we rely on it.
- **not relevant**: no action needed.

Read-only evidence: `git diff ffc07fc upstream/main -- <path>` and `git show <sha>`. None of the claims below were tested against a built upstream `lsc`: this environment has no `node_modules` and no Dafny. Items marked *verify* need a run after the port.

## Summary: top actions, most urgent first

- [x] **1. Re-apply the HOOK patches to the new engine.** These files moved substantially: *(Done: engine commits 2d6b68e and 052be79 on `feat/python-frontend-port`.)*
  - `lsc.ts`: `runFile` now loads TypeScript through `SourceProjects` (`projects.load(absPath)`) and runs `assertNoLiveAliasMutations` after resolve.
  - `resolve.ts`: five `parseExpr` spec sites, `resolveSpecs(…, threadAcrossSpecs)`, the extern-contract error text, and the ghostLet `s.init.match(...)`.
  - `extract.ts`: `renameRawStmt` is gone, and `collectSpecNames(spec: string | null)` is new.
  - `specparser.ts`: the new `renameSpecVariables`.
  - `info-command.ts`: `parseTsType` → `parseSpecType`.

  Section 1.4 has the site-by-site list.
- [x] **2. Mark `list(xs)` copies `freshClone: true` in the Raw IR.** The new live-alias pass (`alias-check-pass.ts`, 5d0716b) runs on all frontends. `lower.py` lowers `list(xs)` to the bare `var xs`, so `ys = list(xs); ys.append(1); return len(xs)` is legal Python that our frontend accepts and upstream now **rejects**. See section 2.1. *(Done; also `[x for x in xs]`, which lowers to the same node.)*
- [x] **3. Regenerate goldens and examples, then re-run `lsc check` and the differential harness.** Emission changed in several places: lifted calls in `and`/`or`/conditional expressions now live inside branches (`_branchN`, de8698c), for-of counters are minted in resolve (f00b5c8), and comprehension binders are no longer alpha-renamed (ed2bc58). When a differential test confirms it, **delete the "Calls inside `and` / `or` / conditional expressions" caveat** from `SUBSET_PYTHON.md`, because de8698c fixed exactly that. *(Done: all goldens, examples and difftest fixtures regenerate byte-identical; every example verifies; new fixture `short_circuit.py`.)*
- [x] **4. Keep upstream's binding-uniqueness invariant in our Raw IR.** After PR #377 the engine assumes that *no binding in a function shadows another*, and the Dafny emitter no longer renames a comprehension binder that its receiver mentions. Our frontend must guarantee this for comprehension, lambda, quantifier and loop-counter names. Add tests (section 2.6). *(Done: binders named like a module function, a name in the iterable or (in code) any local are renamed; `test_raw_ir_v2.py` checks the invariant over every program.)*
- [x] **5. Emit structured `type: Ty` next to `tsType` before M3.** `parseTsType` is gone. Bare `tsType` strings are now parsed by the self-verified `parseSpecType`, which still accepts everything we emit today (checked: `int`, `boolean`, `void`, `int[]`, `int[][]`, `nat`). M3 needs `Ty` because the string route collapses homogeneous tuples to `seq` and distinguishes the `null` and `undefined` sentinels (section 1.1). *(Done, and required: envelope version 2.)*

---

## 1. Raw IR / interchange contract

### 1.1 Structured `Ty` in Raw IR; `parseTsType` removed (PR #415: 5d7c12f, 6a77720, cc729cc, 7fbb93e, 0463322, c594dc2, 379698f, b1b3ccc, ae99657; all first released in v0.6.17)

Every type-carrying Raw IR node gained an optional structured `type`/`returnTy`, populated by the TS extractor (`extract-types.ts`). `types.ts` lost `parseTsType`, `initTypeParser` and its ts-morph dependency. When `type` is absent, resolve falls back to `parseSpecType(tsType)` (`spec-type.ts` over the Dafny-verified `spec-type-parser.ts` kernel), for example `resolveRawType(ty, tsType, overrides)` = override, else `ty ?? parseSpecType(tsType)`.

New optional fields, from `tools/src/rawir.ts` at `upstream/main`:

```ts
RawParam      { name; tsType: string; type?: Ty }
RawFunction   { …; returnType: string; returnTy?: Ty; … }
RawLet        { …; tsType: string | null; type?: Ty; … }
RawClass      { fields: { name; tsType: string; type?: Ty }[]; … }
RawConst      { name; tsType: string; type?: Ty; value }
RawExtern     { …; returnType: string; returnTy?: Ty; … }   // params are RawParam (type?)
RawExpr havoc          { kind: "havoc"; tsType: string; type?: Ty }
RawExpr emptyCollection{ …; tsType: string; type?: Ty; initElems?; fromSpec?: true }
RawExpr record         { spread; fields; assertedTsType?: string; assertedType?: Ty }
RawExpr lambda         { params: RawLambdaParam[]; body; returnTsType?: string; returnTy?: Ty }
RawExpr var/call/index/field  { …; freshClone?: true }        // see 2.1
interface RawLambdaParam { name; tsType?; type?: Ty; inferredTsType?; inferredType?: Ty;
                           rest?: true; defaultValue?: RawExpr }
// TypeDeclInfo.FieldInfo { name; tsType; type?: Ty; optionalKey?: boolean }
// TypeDeclInfo           { …; aliasOfTy?: Ty; constEnumMembers?: { name; value: number }[] }
```

**Not** given a `type`: `RawGhostLet.tsType` (resolved via `parseSpecType`), and `forall`/`exists` `varType` (`"int"` is special-cased; anything else goes to `parseSpecType`).

The `Ty` union (`typedir.ts`), with the new members marked:

```ts
type Ty =
  | { kind: "bool" } | { kind: "nat"; big?: boolean } | { kind: "int"; big?: boolean } | { kind: "real" }
  | { kind: "string"; values?: string[] } | { kind: "void" }
  | { kind: "null" }                                                        // NEW
  | { kind: "array"; elem: Ty } | { kind: "tuple"; elems: Ty[] }
  | { kind: "map"; key: Ty; value: Ty } | { kind: "set"; elem: Ty }
  | { kind: "optional"; inner: Ty; absent?: "undefined" | "null"; fromNullish?: true }  // absent/fromNullish NEW
  | { kind: "nullish"; inner: Ty }                                          // NEW: T | null | undefined
  | { kind: "user"; name: string } | { kind: "fn"; params: Ty[]; result: Ty } | { kind: "unknown" }
```

`parseSpecType` accepts: `number`/`int`, `nat`, `bigint`, `real`, `boolean`/`true`/`false`, `string`, `null`, `void`/`undefined`, `unknown`/`any`, `T[]`, `readonly T[]`, `Array<T>`/`ReadonlyArray<T>`, `Set<T>`/`ReadonlySet<T>`, `Map<K,V>`/`ReadonlyMap<K,V>`/`Record<K,V>`, `[A, B]` tuples, unions, function types and string/number literals. It fails closed on variadic tuples and `Readonly<T>`. Measured with the upstream kernel:

| Our `tsType` | `parseSpecType` result |
|---|---|
| `int` / `boolean` / `void` / `nat` | `int` / `bool` / `void` / `nat` |
| `int[]`, `int[][]` | `array<int>`, `array<array<int>>` |
| `[int, boolean]` | `tuple` |
| `[int, int]` | **`array<int>`** (homogeneous tuples collapse to `seq`, as before) |
| `int \| undefined` | `optional<int>` (absent `undefined`) |
| `None` | `user "None"` (we never emit this) |

Actions:

- [x] **must adapt now (none required for M2):** our strings still parse. Remove the stale docstring in `python/lemmascript_python/pytypes.py` ("parsed by the engine's `parseTsType`").
- [x] **port (before or at M3):** add `PyType.ty` and emit `type`/`returnTy` alongside `tsType` on params, return, `let`, lambda params, `havoc` and `emptyCollection`. Keep `tsType`: it is still a required string, and the extractor's brownfield name scan reads it. Mapping: `int` → `{"kind":"int"}`, `bool` → `{"kind":"bool"}`, `None` return → `{"kind":"void"}`, `list[T]` → `{"kind":"array","elem":T}`. For M3: `Optional[T]` → `{"kind":"optional","inner":T}` (default absent `undefined`; never emit `null`/`nullish`), and `tuple[A, B]` → `{"kind":"tuple","elems":[A,B]}`. *Verify* that homogeneous `{"kind":"tuple"}` works end to end, since TS never produces one. Otherwise accept seq-collapse for `tuple[int, int]` and document it. *(M3: it did not — resolve threaded no tuple expected type into lets, assignments, arguments or fields, so `[a, b]` became a `seq`. The engine hook now threads it, and homogeneous tuples stay tuples.)*
- [x] **port (M3):** a ghost `let` has no `type` field. Either extend the hook (`RawGhostLet.type?: Ty`) or keep emitting a `parseSpecType`-valid `tsType`. *(Done: the hook takes `RawGhostLet.type`, which wins over the text and is the initializer's expected type.)*
- [x] **decide:** envelope `version` stays `1`, because all new fields are optional. Bump to 2 only if `type` becomes required from the Python side. Document in `frontend.ts` that `type` fields are accepted. *(Decided: version **2**. The hook requires `Ty` on every type-bearing node and rejects version 1 with a regeneration hint.)*

### 1.2 New and changed Raw IR expression semantics

| Change | SHA / PR | Contract detail | Python action |
|---|---|---|---|
| `freshClone?: true` on `var`/`call`/`index`/`field` | 5d0716b (#388) | Marks an explicit shallow clone (`[...a]`, `new Map(m)`, `new Set(s)`). The alias pass treats it as a fresh top-level object. | **must adapt now** (2.1) |
| `null` is distinct from `undefined` | 3ddd9d9 (#391) | The spec parser now yields `var "null"` (it used to map to `undefined`). In specs, `==`/`!=` against `null`/`undefined` stays *loose*; everything else normalizes to `===`/`!==`. | port (M3): emit `var "undefined"` for `None` and `===`/`!==` for `is`/`is not` *(done; `== None` is rejected)* |
| `record.assertedType` / `assertedTsType` | 8c2a339 | A tagged record literal keeps the asserted union type (`{…} as Shape`). | port (M3): set it when constructing a variant of a dataclass union *(done, on every record literal)* |
| `lambda.params: RawLambdaParam[]` (`rest`, `defaultValue`), callback binding | f75c17f, 91beaa9 (#293) | Inline callbacks bind JS argument lists: `(elem, index, array)` for `map`/`filter`/`some`/`every`/`find*`, and `(acc, elem, index, array)` for `reduce`. Our one-parameter lambdas are unchanged. | inherit; port (M2 follow-up): `enumerate` comprehensions → `xs.map((x, i) => …)`, `sum(xs)` → `reduce` |
| `emptyCollection.fromSpec` | 3ddd9d9 | Spec-side `new Set<T>()` / `new Map<K,V>()` | port (M4) |
| `TStmt forof.idx` | f00b5c8 (#384) | Resolve mints the counter (`_x_idx`, `_x_idx2`, … per head name, in source order). Typed IR only. | inherit; golden refresh |
| `TExpr checkedUnwrap`, `assign.ownerVariants` | 4fb1af6, 933ebcc | Typed IR only | not relevant (until M3) |

### 1.3 Envelope, CLI and output schema

- [x] **inherit:** `lsc extract` prints the Raw IR, now with `Ty` objects for TS sources. Use `lsc extract foo.ts` as the reference for the shapes our frontend should emit.
- [x] **inherit:** `lsc info` renders signatures with `p.type ?? parseSpecType(p.tsType)` (`info-command.ts`). The `info --typed` schema has no other change. Keep our `${displayName}.json` output path.
- [x] **check:** `collectIdentifiers` (`frontend.ts`) walks keys such as `name`, so user-type names inside the new `Ty` objects become reserved identifiers. That is harmless; just confirm no golden churn.
- [x] **inherit:** a new `"unread-annotations": "off"|"warn"|"error"` option (file-overridable, default `warn`; a7b2b63, 9bf286a, d4c0e77; #239, #259) applies to TS `//@` comments only. The Python frontend already *errors* on any unclaimed `#@`, which is stricter. Decide whether `FILE_OPTIONS` should accept the key (as a no-op) for parity, or keep rejecting it. *(Decided: `FILE_OPTIONS` keeps rejecting it; unclaimed `#@` is always an error.)*
- [ ] **inherit:** a new `"proof-files"` config key (441001b, 200e294; #406), not file-overridable. It maps a source path, relative to `lemmascript.json`, to extra `.dfy` files verified with it. It works for `foo.py` keys through `resolveDafnyProofFiles(absPath, …)`, and is useful for Python projects with shared lemma files (M5/M6 docs).

### 1.4 HOOK port map (where each of our patches lands on `upstream/main`)

- [x] `rawir.ts`: re-add `RawSpec = string | RawExpr` and change `requires`/`ensures`/`decreases`/`invariants`/`doneWith`/ghost `init`/`value`/assert `expr`. The file now imports `Ty` from `typedir.js`.
- [x] `specparser.ts`: re-add `parseSpec`. The new `renameSpecVariables(input: string, …)` is string-only and called from TS extraction only, so it needs no change.
- [x] `resolve.ts`: change `parseExpr(...)` → `parseSpec(...)` at `resolveSpec`, `resolveSpecs` (now `(specs, ctx, threadAcrossSpecs = false)` with `collectAndChainNarrowings`), ghostLet, ghostAssign and assert (about lines 2025–2640).
  - ghostLet now computes `collTsType` and `parseSpecType(collTsType)`, so keep the `typeof s.init === "string"` guard.
  - The extern-contract error now interpolates the spec (``//@ ${kind} ${s}``, 30f5a60). Render a `RawSpec` object sensibly there (M5).
  - `setStructuralEquality`/`warnRefEq` still exist (about line 727).
  - The `floordiv`/`floormod` typing hook goes before `["+", "-", "*", "%"]` (about line 1435).
- [x] `transform.ts`: the floored-op hook site is intact (just before the `JSRem` branch, about line 1177; `_opts.backend` still exists). Also see 2.2.
- [x] `dafny-emit.ts`: `needPreamble` for `FloorDiv`/`FloorMod` goes next to the `JSFloorDiv`/`JSRem` lines (about line 677). `PREAMBLE_CODE` is at about line 1733.
- [x] `extract.ts`: our `renameRawStmt` edit is moot (the function is gone). `collectSpecNames(spec: string | null)` at about line 3073 only sees TS specs, so no change is needed. Keep any cast minimal.
- [x] `lsc.ts`: split `runFile` again. The TS path is now `projects.load(absPath)` + `effectiveOptions` + `stringModelValidator` + `extractModule`. External sources must bypass `SourceProjects` (and `runBatch` creates one `SourceProjects` per batch). Keep `assertNoLiveAliasMutations(resolveModule(raw))` for both paths. The new early "Unknown command" validation and `lsc guard` dispatch need no change.
- [x] `config.ts`: re-add the `frontends` skip in `validateOptions` and `loadFrontends`. `parseOptionValue` was refactored (it now handles `proof-files`), so re-check the `fail(...)` helpers.
- [x] `info-command.ts`: `FnInfo.requires/ensures/decreases` become `RawSpec[]` again. Upstream imports `parseSpecType` instead of `parseTsType`.
- [x] `tools/tests/external-frontend.test.ts`: it now runs in upstream's sharded `unit-tests` job (`tools/test-fixtures.sh --unit`, which runs `npm run build` first). Add cases for a `type`-carrying envelope and for `freshClone`.

---

## 2. Engine semantics changes

### 2.1 Live-alias mutation rejection (Milestone 3, 5d0716b, PR #388; v0.6.13): **must adapt now**

`assertNoLiveAliasMutations` runs on every module after resolve. It rejects an in-place mutation of a binding while another alias of it is live. The pass counts these as mutations:

- `push`/`unshift`/`sort` on arrays;
- `set`/`add`/`delete` on maps and sets;
- `pop`/`shift`;
- `x = x.with(i, v)` (our `xs[i] = v` lowering);
- dotted field assignments.

Read-only sharing and dead-source moves are allowed. `var`/`field`/`index` initializers create aliases. `call` (`slice`, `map`, `filter`), `binop` (`+`, `arrayConcat`), `record` and `arrayLiteral` do not, except shallow nested refs.

- [x] **must adapt now:** in `lower.py`, the `list(xs)` branch (`return raw, ty  # a copy is the same value in the model`, about line 1138) must return `{**raw, "freshClone": True}` when `raw` is a `var`/`field`/`index`/`call`. Add a regression: `ys = list(xs); ys.append(1); return len(xs) + len(ys)` must still verify.
- [x] **check for semantic impact:** audit other Python copy forms that lower to an aliasing node, such as `for` snapshot lets over `grid[i]` (`index` sets `derefBases`). Run `test_review_m2.py`/`test_extract_m2.py` and all examples through the ported `lsc`. Any new rejection there is a spurious (fail-closed) false positive: fix it with `freshClone` where Python really allocates. *(Audited. One conservative engine rejection: `for x in grid[i]` that modifies `grid` (TypeScript gets the same error). It is documented, with `list(grid[i])` as the fix, and tested.)*
- [x] **note:** the engine pass does **not** replace our aliasing rule. `xs.extend(ys)` lowers to `xs = xs + ys` (an `arrayConcat` rebind), which the pass treats as a rebinding, not a mutation. Keep the frontend's fresh-local rule as the primary guard.
- [x] **docs:** `SUBSET_PYTHON.md` § Aliasing can mention that the engine independently rejects live-alias mutations, as defence in depth.

### 2.2 Division and modulo

- [x] **inherit:** TS `%` on int → `JSRem`, bigint `/` → `JSTruncDiv`, and `Math.floor(a / b)` → `JSFloorDiv`. These are unchanged and do not touch our `floordiv`/`floormod` ops.
- [x] **port (M3):** new op sets enumerate arithmetic and miss our ops. Add `floordiv`/`floormod` to: *(Done in the engine hook commit 2d6b68e, ahead of M3.)*
  - `ARITH` in `checked-reads.ts` (line 20) and `narrow-checks.ts` (line 76): stale-optional arithmetic checks;
  - `hasPreconditionExpr` in `transform.ts` (about line 2648, `e.op === "/" || e.op === "%"`): it decides whether an optional comparison must evaluate a precondition-bearing operand (`let _cmpN`, #349).

  None of these sees optionals until M3, but a `FloorDiv` with `b == 0` inside an optional comparison could otherwise be skipped in the `None` arm.
- [x] **not relevant (Lean):** Lean now lowers `Math.floor(a/b)` to `Int.fdiv` (acb8069, 2eea33c; #413). If Python ever targets Lean, `FloorDiv`/`FloorMod` map to `Int.fdiv`/`Int.fmod`.

### 2.3 Slices

- [x] **inherit:** under `safe-slice`, one-argument `arr.slice(lo)` now also goes through `SafeSlice(arr, lo, |arr|)` (8dd42e2, #279). We always emit two arguments, so nothing changes for us.
- [x] **not relevant:** negative literal slice bounds rewritten to `|xs|-N` (fc11c88, #313) apply only *without* `safe-slice`. Python always enables `safe-slice`.

### 2.4 Short-circuit and conditional calls (de8698c, PR #247; v0.6.7): **inherit, then update docs**

Calls lifted out of the right operand of `&&`/`||` (when both sides are `bool`) and out of conditional branches are now bound **inside** the selected branch: `var _branchN := left; if _branchN { …; _branchN := right }`, and for a conditional, a havoc-initialised `_branchN` assigned in each arm. Python `and`/`or` in value positions already require `bool` operands, so this applies.

- [x] Add a differential and verify test, e.g. `return n > 0 and loopy(n)` where `loopy` requires `n > 0`. Then **remove** the `SUBSET_PYTHON.md` caveat "Calls inside `and` / `or` / conditional expressions".
- [x] **check:** `dafny translate py` must compile `var _branchN: T := *;` in methods. Dafny compiles `*` to a default value for auto-init types; the differential harness will confirm.

### 2.5 Truthiness

- [x] **not relevant:** fail-closed truthiness for undeclared or opaque user types (5329c13), function-typed truthiness (c542811) and numeric-union truthiness (16d7423, #248). The Python frontend always emits explicit conditions (`n != 0`, `len(xs) > 0`, or a bool). Spec pass-through calls to ghost functions (type `unknown`) reach `asCondition` unfolded, which is unchanged in effect.

### 2.6 Lexical names: no shadowing in Raw IR (PR #364 bfd6c3a/cbba9c6/d2cacac; PR #377 ed2bc58; v0.6.12): **check for semantic impact**

Narrowing and union-match substitution now identify variables *by name*. TS extraction (`lexical-names.ts`) guarantees that **after extraction no binding in a function shadows another**. That covers locals, loop variables, callback parameters, and callback parameters whose receiver mentions their name. Sibling scopes may reuse names, and parameters keep their spelling. Two consequences:

- `dafny-emit.ts` `comprehensionBinder` **no longer alpha-renames** a lambda parameter that is free in its receiver (`renameFreeVar` was removed). `mk(n).some(n => …)` would now be emitted as `exists n :: n in mk(n) && …`, which is capture.
- Resolve freshens a quantified variable that reuses a name in scope.

Actions:

- [x] Python rejects a comprehension or quantifier variable that shadows a local, but a name that is only a *module function* or *ghost* name may slip through: `[f for f in f(xs)]` is legal Python, because its iterable is evaluated outside the comprehension scope. Add tests, and either reject this or freshen the binder in `lower.py`.
- [x] Before M3 Optional narrowing: assert in tests that our Raw IR never has a nested `let`/loop/lambda binding equal to an enclosing binding or a parameter. Loop counters reuse names by `assign`, which is fine.

### 2.7 Lists: `pop`/`shift` and Option

- [x] **inherit:** the `Option` datatype is now declared when only local optionals use `Some`/`None` (02047ed, #365; it fixes #357). This is the "unresolved `Some`/`None`" we hit with `pop()`.
- [x] **inherit:** `pop`/`shift` lowering is unified (482ac11, v0.6.15). The receiver is written back before the target is assigned. `pop()!` returns `arr[|arr|-1]`, so Dafny must prove the list is non-empty, which matches Python's `IndexError`. An unasserted `pop()` returns an `Option`. A *discarded* `pop()` is guarded (a no-op on an empty list).
- [x] **port (M2 follow-up, or M6 parity):** support Python `x = xs.pop()` by emitting the same Raw IR TS produces for `xs.pop()!` (check with `lsc extract` on a TS sample). For a bare `xs.pop()` statement, do **not** use the discard form, because Python raises on `[]`: bind it to a throwaway `let` with `nonNull` so non-emptiness must be proven. `pop(i)` and `insert` stay unsupported. This is subject to the alias pass (2.1). *(Done in M3: both forms lower to `nonNull(pop())`, the statement into a throwaway `_popped` let; `pop()` elsewhere in an expression is rejected.)*

### 2.8 Other engine semantics we inherit

| Change | SHA / PR | Impact on our emitted IR |
|---|---|---|
| `Math.min`/`max` with one or 3+ args; real variants | 3b476da (#334), 40cd7ce (#291) | We fold `min(a, b, c)` into binary `Math.min` ourselves, so nothing changes. We could now emit n-ary `Math.min`; that is optional. |
| `#@ pure` on a loop body emits `function by method` + a `<name>_fun_spec` stub that the `.dfy` must complete | PR #299 | **check**: no Python example uses `#@ pure` on a loopy function. Document it in `SUBSET_PYTHON.md` (M6). |
| Purity classification (`computePureFns`/`isSyntacticallyPure`) | — | Unchanged, apart from collecting calls in lambda defaults. |
| Exponent-form numeric literals expanded at emission | 794b173 (#255) | Not relevant: we emit `num` ≤ 2^53 and `bigint` above that. |
| Collection builtin args coerced to element, key or value type | de68f01 (#404) | Inherit (M4 sets/dicts). |
| Peephole: constructor args, map entries, map-get bindings | f8a6d83 (#283), e81d059 (#302) | Inherit; golden churn is possible. |
| Escaped Dafny string literals | 33b5f81 (#289) | Inherit (M4). |
| `#349`: optional comparisons evaluate precondition-bearing operands eagerly (`let _cmpN`) | 4fb1af6 | M3; see 2.2 for the `floordiv` gap. |

---

## 3. New TS features with a Python counterpart

| Upstream feature | SHA / PR | Python counterpart | Milestone |
|---|---|---|---|
| `Nullish<T>` datatype for `T \| null \| undefined`; `Option` tracks its absent sentinel | 3ddd9d9, 3540adc (#391), fb86751 (#395) | `Optional[T]` should use plain `optional` with the `undefined` sentinel. Never produce `nullish`. | M3 *(done: `optional` with the default `undefined` sentinel)* |
| Narrowing rewrite: `while` guards, definite assignment, checked reads, `Place` write-back on narrowed optionals and union variants | c273752, 5d0716b, 4fb1af6 (#388); b4ac1c8 (#408) | `if x is not None:`, `while node is not None:`, `x = x or default`. In-place `xs.append` on a narrowed `Optional[list]` writes back. | M3 *(done for if/elif/while, `and`/`or`, conditionals, early exits, `==>`; `x = x or default` and in-place changes to a narrowed `Optional[list]` are rejected)* |
| Optional comparison with the optional on the right is mirrored | 22b3402 (#241) | `0 < opt` style comparisons (only after narrowing in Python) | M3 *(not needed: ordering an unnarrowed optional is rejected, as Python raises)* |
| Discriminated-union fixes: remaining-variant narrowing, switch payloads, imperative live union matches | 187daf3 (#400), f4c2e27 (#397), 933ebcc (#405/#407), 4fb1274 (#409) | `match` on a union of frozen dataclasses, `case _:` default arm, `isinstance` chains | M3 *(done)* |
| RawSwitch contract: no fallthrough, and a `break` left in a case body is a **loop** break (TS extract eliminates switch-breaks first: b6d78b7, 06e656b, 39698e2; #414) | — | Python `break` inside `match` exits the loop, so map it directly. Never emit a "switch exit" break. | M3 *(done)* |
| Tagged record equality and asserted union type on literals | 2c7d2e5 (#319), 8c2a339 | Dataclass `==` (structural; our envelope declares `equality: "structural"`). Set `assertedType` on variant construction. | M3 *(done)* |
| Constructor-name collision handling; string-literal union names sanitized (`'` suffixes) | b76e901 (#317) | `Literal["a-b", "a_b"]` and `Enum` member names | M3 *(inherited; Literal values must start with an ASCII letter, and a standalone record or a function may not share a constructor's name)* |
| Numeric const enums: integer semantics, `TypeDeclInfo.constEnumMembers` | c648203, 7416247, ae1ea67 (#246) | `IntEnum` with literal int values. Emit `constEnumMembers` and inline member values. | M3 *(not done: `IntEnum` is rejected in M3)* |
| Optional enum fields; spread copies a present `null`/`undefined` field | d20adcb (#245), 2ef7ebe (#243) | `Optional[Color]` dataclass fields; `dataclasses.replace` | M3 *(done)* |
| String-literal members preserved in array unions | b7ae0d3 (#333) | `list[Literal[…]]` | M3 *(done)* |
| String indexing `s[i]` → one-element string `[s[i]]` | 09ea298, cf48174 (#320) | Python `s[i]` (1-char `str`): direct mapping | M4 |
| `s.lastIndexOf(sub[, from])` (Dafny) | 5fa32f1 (#275) | `s.rfind(sub)`; `rindex` with a requires | M4 |
| Explicit search positions clamp to `[0, \|s\|]` (`indexOf`/`includes`/`startsWith`/`endsWith`) | 4580632, 29650a9 (#232) | `s.find(sub, start)`, `s.startswith(p, start)`. **Python counts a negative `start` from the end; JS clamps it to 0.** Normalize negative literals in the frontend, as `index_expr` does, and require non-negative otherwise. | M4 |
| `toLowerCase`/`toUpperCase` are axiomatic, specified only for ASCII input (a soundness fix) | 64a6b7c (#329, #312) | `str.lower()`/`upper()`: sound but weak for non-ASCII. Document that proofs need an ASCII precondition. | M4 |
| `ReadonlySet`/`ReadonlyMap` types and cloning | 7da8bbb (#315), 3520a91 (#444) | `frozenset[T]`, `Mapping[K, V]` (read-only views) | M4 |
| Callback index/array arguments (`CallbackIndices`) and `reduce` binding | f75c17f, 91beaa9 (#293) | `[f(i, x) for i, x in enumerate(xs)]`, `all(xs[i] <= ys[i] for i, _ in enumerate(xs))`, `sum(xs)` / `functools.reduce` | M2 follow-up / M6 |
| Extern contracts are no longer swallowed (resolution errors now fail) | 30f5a60 (#249) | `#@ extern` with `requires`/`ensures` | M5 |
| `proof-files` registration | 441001b (#406) | Shared Dafny lemma files for Python modules | M5 / M6 |
| `lsc guard` (runtime precondition guards via `lemmascript-guard`; Node ≥ 22) | bae9641 (#260), 4940c5e (#261) | Possible Python runtime-guard generator from `#@ requires`. Out of scope today. | M6 (idea) |
| `Number.isSafeInteger`, `Math.trunc`/`round`, real `Math.*`, `BigInt()`/`Number()` | 584a7b4 (#277), e51526d (#335), 40cd7ce, a5e11f1 (#273) | None: Python ints are unbounded and floats are excluded | not relevant |
| Assignment expressions rejected as values; lost-write fix | bb5ca1a (#372) | Python's `:=` is already unsupported | not relevant |

---

## 4. Bug fixes in lowering and emission that we inherit

- [x] **Calls hoisted out of short-circuit `&&`/`||`/ternary** (de8698c, #247): **fixed**. Remove our documented workaround after testing (2.4).
- [x] **List `pop()` producing undeclared `Some`/`None`** (02047ed, #365; 482ac11): **fixed** upstream. We still reject `pop`, so enabling it is a choice (2.7). *(Enabled in M3.)*
- [ ] **`sum`/`reduce`:** nothing new beyond callback binding. `reduce` with an initial value was already supported, so `sum(xs)` → `xs.reduce((acc, x) => acc + x, 0)` is available whenever we want it.
- [x] **Method-call lifting / narrowing substitution** (4b4e0fb, 94890ea, 34edce3, 17f9bce; #358): substitution stops at shadowing declarations and enters lambdas and loop specs. Inherit, given the 2.6 invariant.
- [x] **For-of counter naming** (f00b5c8, #384): the second loop over the same head name is `_x_idx2`, and specs can now name it. Golden churn only.
- [x] **Safe-slice one-argument** (8dd42e2): inherit (not exercised).
- [x] **Optional narrowing fixes** (1d08722, 22828aa, ebdc4d5, cb7e3b5, 04da3cd, fb86751): inherit for M3. *(Inherited; the frontend narrows only where these rules do, and the M3 goldens exercise if/elif, `and`/`or`, conditionals, early exits, `while` and `==>`.)*
- [x] **Lean emitter fixes** (v0.6.16: `_loopReturned`, `Int.fdiv`, match arms, freshened binders): not relevant (Python is Dafny-only).

---

## 5. Tooling and workflow

| Change | SHA / PR | Action |
|---|---|---|
| `regen` merges with `git merge-file --diff-algorithm=minimal`; the proof is written only on a clean merge; Git < 2.44 falls back with a warning | 406d361 (#300, fixes #280), 6b7278c, 018a054 | **check:** this container has git **2.43.0**, so expect the fallback warning locally. CI runners are newer. |
| `gen`/`gen-check`/`check` seed `foo.dfy.base` from the previous `.dfy.gen` when generation changes beside an existing `.dfy`; `check`/`gen-check` remove it once additions-only passes | 427ed59 (#382) | [x] Add `*.dfy.base` and `*.dfy.merged` to `python/.gitignore` (neither the root nor `python/` ignores them). Our `python-golden` job runs `lsc gen` and then `git diff --exit-code`, so an untracked `.dfy.base` won't fail it, but it should not be committed either. |
| Additions-only check hardened. Added lines may not use `assume`, `expect`, `decreases *`, `{:axiom}`, `@Axiom`, `{:verify false}`, `{:only}`, `@VerifyOnly`, `{:extern}` or `// lsc options:`. Inside a generated header no added `requires`, no split or extended signatures; complete `ensures`/`modifies`/`reads`/`decreases` clauses are OK. | 850eb37, 72a781a (#327), dd462ee (#381), 598d217 | **inherit:** no `python/examples/*.dfy` contains `assume`/`axiom` (grepped). Re-run `lsc check` over `python/LemmaScript-files.txt`. Mention the rule in `python/README.md`. |
| Bounded diff output (`--numstat`); patch diagnostics for large proofs | 2a95251, 97ef99d (#385) | inherit |
| Run log: `lsc` version may be `null`; registered proof files are hashed | f0c9043, a8edd55 (#237), 200e294 | inherit (CI keeps `LSC_RUN_LOG: 'false'`) |
| One ts-morph project per batch (`SourceProjects`) | 996880f (#257) | **must adapt** in the `lsc.ts` hook (1.4) |
| Early "Unknown command" validation; `lsc guard`; `config` listed as a command | lsc.ts | inherit |
| Root `LemmaScript-files.txt` now exists (`tools/src/alias-check.ts`, `places.ts`, `spec-type-parser.ts`: self-verified engine kernels) and is checked by the `self: true` case-study matrix entry | d077238 (#389) | Not relevant to `python/LemmaScript-files.txt`. Don't add `.py` entries to the root file. |
| CI split: `tools` (fixtures + `dafny verify formal/narrowing-model.dfy`), `unit-tests` (2 shards), `generated-lean`, `generated-dafny`, `examples-dafny`, plus case studies with staging branches and a guard job | 10711e9 (#368), 56981f9 (#366), 4940c5e | [x] Rebase `.github/workflows/python.yml` (ours, separate file, so no textual conflict). Keep `npx tsx --test tools/tests/external-frontend.test.ts`. Upstream's `unit-tests` already globs `tools/tests/*.test.ts`, so our hook test runs twice. That is harmless; optionally drop it from `python.yml`. |
| `tools/test-fixtures.sh` takes `--unit [node-test-args]` / `--fixtures` and runs `npm run build` first | 10711e9 | inherit |
| `formal/narrowing-model.dfy` verified in CI; `tools/fuzz` differential fuzzers (`npm --prefix tools run fuzz:*`, new devDependency `fast-check`) | d4647da, c273752 | Not relevant. Our Hypothesis harness plays the same role. |
| `package.json`: version 0.6.17, `optionalDependencies: lemmascript-guard ^0.1.0` | 111dd61 | inherit. `npm ci` pulls an optional dependency; fine in CI. |
| Dafny pinned at **4.11.0** in `.github/actions/setup-dafny` (unchanged) | — | No action. |

---

## 6. Docs and spec changes to reflect

- [ ] **`SUBSET_PYTHON.md`:** *(First three bullets done (M3 in the M3 commit); the `#@ pure` bullet remains.)*
  - Remove the "Calls inside `and`/`or`/conditional expressions" paragraph once 2.4 is confirmed.
  - Add a sentence under Aliasing about the engine's live-alias rejection (2.1).
  - For M3, base Optional on upstream SUBSET.md's new row: `T | undefined` → `Option<T>`, strict `===` distinguishes sentinels, loose `== None`-style comparisons match either. Our `is None` should map to strict `=== undefined` on an `undefined`-sentinel Option.
  - Add a row for `#@ pure` on loop functions (`_fun_spec` stub; SPEC.md §, PR #299).
- [x] **`python/README.md`:** note the hardened additions-only rules (no `assume`/`{:axiom}`/added `requires` in `.dfy`) and `.dfy.base` handling.
- [x] **Root `README.md`:** upstream restructured it. Case studies moved to `CASE_STUDIES.md`, a CI badge and "Runtime precondition checks" (guard) section were added, and it links `CONTRIBUTING.md`. Re-insert our "Python frontend (fork)" section after the intro, and update "Based on LemmaScript v0.6.5 (`ffc07fc`)" → v0.6.17 (`111dd61`).
- [x] **`CHANGELOG.md` (fork-only):** add an "Upstream sync" entry for v0.6.17 (`111dd61`) that lists the re-applied hooks and the `freshClone` adaptation.
- [x] **`AGENTS.md` (upstream):** two changes. The additions-only rule now lists the forbidden constructs, and case-study entries live in `CASE_STUDIES.md`. Nothing Python-specific is needed.
- [ ] **New upstream docs worth reading before M3 and M4:**
  - `DESIGN_LEXICAL.md`: the no-shadowing invariant (2.6).
  - `ARCHITECTURE_NARROWING.md`: `someMatch` vs `checkedUnwrap`, and `Place` write-back.
  - `CONTRIBUTING.md`: "let the backend check, prefer fallthrough to throwing, keep generated output stable, add end-to-end examples". Adopt these rules for `lower.py` reviews.
  - `DESIGN_STRINGS.md`: ASCII-only case conversion (M4).
  - `SPEC.md` §§: callback arguments, lexical scope, strict vs loose equality, Nullish, numeric const enums, string search positions.
  - `SPEC_DAFNY.md`: new preamble rows `CallbackIndices`, `StringSearchPosition`, `StringStartsWithAt`/`EndsWithAt`, `TruncReal`, `Nullish<T>`, and the regen `--diff-algorithm=minimal` paragraph.
- [ ] **`TOOLS.md`:** the pipeline now has an `alias-check` stage between narrow and transform. Mirror that in any Python pipeline diagram (`python/README.md`, if added).

---

## Appendix: upstream releases v0.6.6 … v0.6.17

| Tag | Date | Theme |
|---|---|---|
| v0.6.6 | 2026-11-04 | Optional-narrowing fixes (binder scoping and collisions, conjunct order, mirrored comparisons); explicit string search positions; run-log version robustness. |
| v0.6.7 | 2026-11-10 | Calls in `&&`/`\|\|`/ternary branches no longer hoisted; numeric const enums; optional enum fields; `unread-annotations` option; one project load per batch; exponent literals. |
| v0.6.8 | 2026-11-10 | `lsc guard` (runtime precondition guards via `lemmascript-guard`) and its CI. |
| v0.6.9 | 2026-11-12 | Array callbacks bound to JS argument lists (`CallbackIndices`); safe-slice for `slice(lo)`; `lastIndexOf`; `Number.isSafeInteger`; real `Math.*`; Dafny string escaping; extern contracts no longer swallowed. |
| v0.6.10 | 2026-11-15 | Regen merges with `--diff-algorithm=minimal`, writing the proof only on a clean merge (#280); `function by method` + `_fun_spec` stubs; case-study showcase split out. |
| v0.6.11 | 2026-11-21 | Additions-only hardening (no `assume`/axiom); string indexing; ASCII-only case conversion; tagged-record equality; constructor-name collisions; negative slice indices; `Math.trunc`/`round`; n-ary `Math.min`/`max`. |
| v0.6.12 | 2026-11-24 | Lexical scoping (no shadowing after extraction); `Option` declared for local optionals; for-of counters minted in resolve; `.dfy.base` preserved across gen/check; header-`requires` and bypass constructs rejected; CI split. |
| v0.6.13 | 2026-11-25 | Narrowing rewrite M0–M4: Dafny core calculus, self-verified `Place` write-back, **live-alias mutation rejection**, checked reads; self-verification in CI. |
| v0.6.14 | 2026-11-25 | `Nullish<T>` for `T \| null \| undefined`; `null` distinct from `undefined`. |
| v0.6.15 | 2026-11-27 | Union narrowing follow-ups (remaining variants, imperative live matches, `checkedUnwrap` on reassignment); unified `pop`/`shift`; `proof-files` config; narrowing-substitution scope fixes. |
| v0.6.16 | 2026-11-29 | Switch-break elimination (guarded `break` no longer escapes to the enclosing loop); Lean fixes (`Int.fdiv`, loop early return, match arms, binder freshening). |
| v0.6.17 | 2026-11-30 | **Structured `Ty` in Raw IR** (PR #415): self-verified `parseSpecType`, `parseTsType` removed, extraction hardening; fail-closed truthiness; `ReadonlySet`/`ReadonlyMap` cloning; uninitialized lets. |
