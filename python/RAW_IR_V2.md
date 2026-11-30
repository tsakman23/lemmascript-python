# Engine port notes: Raw IR v2 (LemmaScript v0.6.17)

For whoever ports `python/` onto `feat/python-frontend-port`. The engine hooks
(`HOOK(external-frontend)`) now take **Raw IR envelope version 2**. This note
says what v2 is, what the engine checks, and what the Python frontend has to
change. Every JSON example below is real output from `lsc extract` on a small
TS file.

## 1. Why the version went to 2

From v0.6.17, upstream Raw IR carries **structured `Ty` objects** next to its
type text, and resolve reads the `Ty` (PR #415). When a `Ty` is missing,
resolve still falls back to `parseSpecType(tsType)`, the self-verified
`//@`-type parser. That parser accepts every string the M2 frontend emits:
`int`, `nat`, `boolean`, `void`, `int[]`, `int[][]`. So v1 payloads *would*
still mostly run. We bump anyway, for three reasons:

1. **The fallback is a compatibility path, not the contract.** `lsc extract`
   (the reference producer) now fills in a `Ty` at every type-bearing node; I
   checked all 96 `examples/*.ts`, and the only nodes without one are
   `let`s with `tsType: null`, which mean "infer". If the Python frontend
   emits the same shape, it is on the path upstream tests. The string route
   loses information that M3 needs. Homogeneous `[int, int]` collapses to
   `seq`, and the `null` and `undefined` absent-sentinels are told apart only
   by `Ty`.
2. **Other parts of the Raw IR contract changed too, and a v1 producer was
   never checked against them.** These are: the live-alias pass and
   `freshClone`, the rule that no binding shadows another (PR #364/#377), and
   `null` now being distinct from `undefined` in specs. Bumping the version
   makes the frontend re-validate against the new engine. Without it, an old
   frontend would quietly get new semantics.
3. **Strict checking gives precise errors now.** The v2 checker (below) names
   the exact node that lacks a `Ty`. That is easier to debug than a fallback
   parse error deep in resolve.

The cost is that the Python frontend must emit `Ty` before it runs at all.
That is a mechanical change in `pytypes.py` plus about seven emission sites
(section 5).

v1 is rejected with:
`Raw IR envelope version 1 was produced for LemmaScript ≤ 0.6.5 type strings; this lsc reads version 2 (structured types) — regenerate with a matching frontend`.

## 2. The `Ty` type (tools/src/typedir.ts, verbatim)

```ts
export type Ty =
  | { kind: "bool" }
  | { kind: "nat"; big?: boolean }
  | { kind: "int"; big?: boolean }
  | { kind: "real" }
  | { kind: "string"; values?: string[] }   // values: members of an inline string-union (`"a" | "b"`), kept for record-index-by-enum
  | { kind: "void" }
  | { kind: "null" }
  | { kind: "array"; elem: Ty }
  | { kind: "tuple"; elems: Ty[] }           // heterogeneous fixed-arity tuple (`[A, B]`); homogeneous tuples lower to `array`
  | { kind: "map"; key: Ty; value: Ty }
  | { kind: "set"; elem: Ty }
  | { kind: "optional"; inner: Ty; absent?: "undefined" | "null"; fromNullish?: true }
  | { kind: "nullish"; inner: Ty }
  | { kind: "user"; name: string }
  | { kind: "fn"; params: Ty[]; result: Ty }
  | { kind: "unknown" }
```

Python mapping: `int` → `{"kind":"int"}` (never `nat`; TS `number` also
extracts as `int`); `bool` → `{"kind":"bool"}`; `None` return →
`{"kind":"void"}`; `list[T]` → `{"kind":"array","elem":T}`. Later
milestones: `Optional[T]` → `{"kind":"optional","inner":T}` (omit `absent`,
which defaults to `undefined`); `tuple[A, B]` →
`{"kind":"tuple","elems":[...]}`; `dict[K, V]` → `map`; `set[T]` → `set`;
dataclass/enum → `{"kind":"user","name":...}` plus a `typeDecls` entry.
`fromNullish` is set by resolve and is never emitted.

## 3. Raw IR fields that carry a `Ty` (tools/src/rawir.ts, types.ts)

In each case the type text is **kept**. It is still a required string, and
`lsc info` / `info --typed` display it. The `Ty` sits beside it as an
optional field in the TS types, but **v2 envelopes must supply it**.

```ts
interface RawParam   { name: string; tsType: string; type?: Ty }               // fn/method/extern params
interface RawFunction { ...; returnType: string; returnTy?: Ty; ... }
interface RawExtern   { ...; params: RawParam[]; returnType: string; returnTy?: Ty; ... }
interface RawConst    { name: string; tsType: string; type?: Ty; value: RawExpr }
interface RawClass    { name: string; fields: { name: string; tsType: string; type?: Ty }[]; methods: RawFunction[] }
interface RawLet      { kind: "let"; name: string; mutable: boolean; tsType: string | null; type?: Ty; init: RawExpr; line: number }
interface RawLambdaParam {
  name: string; tsType?: string; type?: Ty;
  inferredTsType?: string; inferredType?: Ty;   // parameter-scope type before defaults resolve
  rest?: true; defaultValue?: RawExpr;
}
// RawExpr members with types:
| { kind: "lambda"; params: RawLambdaParam[]; body: RawExpr | RawStmt[]; returnTsType?: string; returnTy?: Ty }
| { kind: "havoc"; tsType: string; type?: Ty }
| { kind: "emptyCollection"; collectionType: "Map" | "Set"; tsType: string; type?: Ty; initElems?: RawExpr[]; fromSpec?: true }
| { kind: "record"; spread: RawExpr | null; fields: {name; value}[]; assertedTsType?: string; assertedType?: Ty }
// types.ts
interface FieldInfo    { name: string; tsType: string; type?: Ty; optionalKey?: boolean }
interface TypeDeclInfo { name; typeParams?; kind: "string-union" | "discriminated-union" | "record" | "alias" | "opaque";
                         values?; discriminant?; variants?: { name; fields: FieldInfo[] }[]; fields?: FieldInfo[];
                         aliasOf?: string; aliasOfTy?: Ty; constEnumMembers?: { name: string; value: number }[] }
```

**Still text only, with no `Ty`.** Upstream left these alone and so did I.
They are parsed with `parseSpecType`:

- `forall` / `exists` `varType: string`. `"int"` is special: resolve may infer
  the binder type from the body. Anything else (`"nat"`, `"int[]"`, …) is
  parsed.
- `ghostLet` `tsType: string | null`.
- `typeAnnotations: { name, type: string }[]` (`//@ type` overrides). These
  win over `type`.

`parseSpecType` accepts `number`/`int`, `nat`, `bigint`, `real`,
`boolean`, `string`, `null`, `void`/`undefined`, `unknown`/`any`, `T[]`,
`Array<T>`, `Set<T>`, `Map<K, V>`/`Record<K, V>`, `[A, B]`, unions, function
types and literals. It does **not** accept `bool` (that parses as a user type
named `bool`), `seq<int>` or `list[int]`. Keep writing `boolean` and `int[]`.

### What the v2 checker enforces (frontend.ts `checkTypes`)

Each check reports the path and line on failure, for example
`function f, line 1: let t.type: missing structured type (Raw IR version 2)`.

- Every function, method and extern param has `type`. Every function, method
  and extern has `returnTy`.
- Every constant has `type`. Every class field has `type`. Every `typeDecls`
  record or variant field has `type`. Every alias with `aliasOf` has
  `aliasOfTy`.
- In bodies, including lambda bodies and constant initializers:
  - a `let` whose `tsType` is not `null` has a `type`;
  - a `let` with `tsType: null` must **not** have one (resolve would ignore it);
  - `havoc` and `emptyCollection` have a `type`;
  - a lambda param with `tsType` has a `type`;
  - a lambda with `returnTsType` has a `returnTy`;
  - a record with `assertedTsType` has an `assertedType`.
- Each `Ty` is well-formed: a known `kind`, and nested `elem`/`key`/`value`/
  `inner`/`elems`/`params`/`result` are `Ty`s too.

`tsType: null` on a `let` still means "infer the type from the initializer".
That is the only way to say "no declared type".

## 4. Envelope v2

```jsonc
{ "format": "lemmascript-raw-ir",
  "version": 2,                                   // required, exactly 2
  "producer": { "name": "lemmascript-python", "version": "…" },  // informational
  "source": "foo.py",                             // optional: header name / display name for *.rawir.json
  "identifiers": ["x", "lo"],                     // optional: seeds setUserNames (plus names found in the IR)
  "directives": {                                 // optional
    "backend": null,                              // "dafny" | "lean" | null; mismatched backend → "Skipped: …"
    "options": { "safe-slice": true },            // validated like lemmascript.json keys; layered over the config file
    "leanModule": null,                           // default: source stem (foo.py → foo)
    "equality": "structural"                      // "reference" (default) | "structural": suppresses the TS ref-equality warning
  },
  "module": RawModule }                           // file + typeDecls/externs/constants/functions/classes arrays
```

Delivery has not changed. `lsc <cmd> foo.rawir.json` reads the file
directly. `foo.<ext>` runs `frontends[".<ext>"]` from `lemmascript.json`
with the path appended, and reads stdout. `.py` with no config entry runs
`python3 -m lemmascript_python extract` (or `$LSC_PYTHON`) with
`PYTHONPATH=<repo>/python`, but only if `<repo>/python/lemmascript_python`
exists. `lsc config foo.py` now reports the envelope-layered options too.

Spec fields still take either annotation text or a **pre-parsed `RawExpr`**
(`RawSpec = string | RawExpr`). Upstream still stores specs as strings and
parses them in resolve, so this hook is unchanged. It covers `requires`,
`ensures`, `decreases`, `invariants`, `doneWith`, ghost `init`/`value`, and
`assert.expr`. It does not cover `contract`, which is free text.

## 5. What the Python frontend must change

1. `extract.py`: set `RAW_IR_VERSION = 2`.
2. `pytypes.py`: add `PyType.ty` that returns the `Ty` dict (section 2).
   Keep `.raw` for the text. Fix the stale docstring (it mentions
   `parseTsType`, which no longer exists).
3. Add `type`/`returnTy` next to every type text the frontend emits:
   - `extract.py:349-351`: params `{"name", "tsType", "type"}`, plus
     `"returnTy"`. Do the same for any extern/method signatures later.
   - `lower.py:401, 533, 553, 623, 667`: `let`s. Add `"type"`. The literal
     `"tsType": "int"` lets get `{"kind":"int"}`.
   - `lower.py:1013`: lambda params `{"name", "tsType", "type"}`.
   - No change at `lower.py:245` (`ghostLet`) or `1080/1081/1213` (quantifier
     `varType`). They stay `parseSpecType`-valid text such as `"int"`,
     `"nat"` or `"int[]"`.
4. `list(xs)` copies must carry `"freshClone": true` on the `var`/`field`/
   `index`/`call` node. Otherwise the new live-alias pass
   (`assertNoLiveAliasMutations`, which runs for every frontend) rejects
   `ys = list(xs); ys.append(1); … xs …`. See the test "freshClone marks a
   copy…" in `tools/tests/external-frontend.test.ts`.
5. No binding may shadow another inside a function (PR #364/#377). The
   engine no longer alpha-renames comprehension binders. Freshen or reject
   names such as `[f for f in f(xs)]`.
6. In specs, `None` should be `{"kind":"var","name":"undefined"}`. The spec
   parser now yields `var "null"` for `null`, and that is a distinct value.
7. Ops: `floordiv`/`floormod` are unchanged (Dafny only; Lean rejects them
   with a clear error). The engine now also counts them in `ARITH`
   (checked-reads, narrow-checks) and in `hasPreconditionExpr`.
8. Regenerate the goldens. Emission changed upstream (`_branchN` for calls in
   `and`/`or`/conditionals, for-of counter minting, and so on). See
   `UPSTREAM_SYNC_v0.6.17.md`.

## 6. Examples (real `lsc extract` output; `exported`, `tsParams`, `contract`, … trimmed only where marked)

TS source:

```ts
export function addMax(a: number, b: number): number {
  //@ requires a >= 0 && b >= 0
  //@ ensures \result >= a && \result >= b
  return a > b ? a + 0 : b;
}
export function sumPrefix(xs: number[], n: number): number {
  //@ requires 0 <= n && n <= xs.length
  //@ requires forall(i: nat, i < xs.length ==> xs[i] >= 0)
  //@ ensures \result >= 0
  let s = 0; let i = 0;
  while (i < n) { /*@ invariants, decreases n - i */ s = s + xs[i]; i = i + 1; }
  return s;
}
export function evens(n: number): number[] {
  //@ requires n >= 0
  //@ ensures \result.length == n
  const out: number[] = []; let k = 0;
  while (k < n) { out.push(2 * k); k = k + 1; }
  return out;
}
```

**(a) Int params** (complete function object):

```json
{"name":"addMax","exported":true,"typeParams":[],
 "tsParams":[{"kind":"simple","binds":["a"]},{"kind":"simple","binds":["b"]}],
 "params":[{"name":"a","tsType":"number","type":{"kind":"int"}},
           {"name":"b","tsType":"number","type":{"kind":"int"}}],
 "returnType":"number","returnTy":{"kind":"int"},
 "requires":["a >= 0 && b >= 0"],"ensures":["\\result >= a && \\result >= b"],
 "contract":[],"decreases":null,"pure":false,"autohavoc":false,"typeAnnotations":[],
 "body":[{"kind":"return","value":{"kind":"conditional",
   "cond":{"kind":"binop","op":">","left":{"kind":"var","name":"a"},"right":{"kind":"var","name":"b"}},
   "then":{"kind":"binop","op":"+","left":{"kind":"var","name":"a"},"right":{"kind":"num","value":0}},
   "else":{"kind":"var","name":"b"}},"line":4}],
 "line":1}
```

**(b) A list param, a loop, and a forall with a typed binder** (complete).
The `forall` here is spec text. Below it is the same spec as the
pre-parsed `RawExpr` a frontend may put in `requires` instead (from
`parseExpr`):

```json
{"name":"sumPrefix","exported":true,"typeParams":[],
 "tsParams":[{"kind":"simple","binds":["xs"]},{"kind":"simple","binds":["n"]}],
 "params":[{"name":"xs","tsType":"number[]","type":{"kind":"array","elem":{"kind":"int"}}},
           {"name":"n","tsType":"number","type":{"kind":"int"}}],
 "returnType":"number","returnTy":{"kind":"int"},
 "requires":["0 <= n && n <= xs.length","forall(i: nat, i < xs.length ==> xs[i] >= 0)"],
 "ensures":["\\result >= 0"],"contract":[],"decreases":null,"pure":false,"autohavoc":false,"typeAnnotations":[],
 "body":[
  {"kind":"let","name":"s","mutable":true,"tsType":"number","type":{"kind":"int"},"init":{"kind":"num","value":0},"line":11},
  {"kind":"let","name":"i","mutable":true,"tsType":"number","type":{"kind":"int"},"init":{"kind":"num","value":0},"line":12},
  {"kind":"while","cond":{"kind":"binop","op":"<","left":{"kind":"var","name":"i"},"right":{"kind":"var","name":"n"}},
   "invariants":["0 <= i && i <= n","s >= 0"],"decreases":"n - i","doneWith":null,
   "body":[
    {"kind":"assign","target":"s","value":{"kind":"binop","op":"+","left":{"kind":"var","name":"s"},
      "right":{"kind":"index","obj":{"kind":"var","name":"xs"},"idx":{"kind":"var","name":"i"}}},"line":17},
    {"kind":"assign","target":"i","value":{"kind":"binop","op":"+","left":{"kind":"var","name":"i"},"right":{"kind":"num","value":1}},"line":18}],
   "line":13},
  {"kind":"return","value":{"kind":"var","name":"s"},"line":20}],
 "line":7}
```

```json
{"kind":"forall","var":"i","varType":"nat","body":{"kind":"binop","op":"==>",
  "left":{"kind":"binop","op":"<","left":{"kind":"var","name":"i"},
          "right":{"kind":"field","obj":{"kind":"var","name":"xs"},"field":"length"}},
  "right":{"kind":"binop","op":">=","left":{"kind":"index","obj":{"kind":"var","name":"xs"},"idx":{"kind":"var","name":"i"}},
           "right":{"kind":"num","value":0}}}}
```

(An untyped binder, `forall(k, …)`, parses to `"varType":"int"`. Spec `==`
parses as `"op":"==="`.)

**(c) A `let` with a list type and a list return** (complete):

```json
{"name":"evens","exported":true,"typeParams":[],
 "tsParams":[{"kind":"simple","binds":["n"]}],
 "params":[{"name":"n","tsType":"number","type":{"kind":"int"}}],
 "returnType":"number[]","returnTy":{"kind":"array","elem":{"kind":"int"}},
 "requires":["n >= 0"],"ensures":["\\result.length == n"],
 "contract":[],"decreases":null,"pure":false,"autohavoc":false,"typeAnnotations":[],
 "body":[
  {"kind":"let","name":"out","mutable":false,"tsType":"number[]","type":{"kind":"array","elem":{"kind":"int"}},
   "init":{"kind":"arrayLiteral","elems":[]},"line":26},
  {"kind":"let","name":"k","mutable":true,"tsType":"number","type":{"kind":"int"},"init":{"kind":"num","value":0},"line":27},
  {"kind":"while","cond":{"kind":"binop","op":"<","left":{"kind":"var","name":"k"},"right":{"kind":"var","name":"n"}},
   "invariants":["0 <= k && k <= n && out.length == k"],"decreases":"n - k","doneWith":null,
   "body":[
    {"kind":"expr","expr":{"kind":"call","fn":{"kind":"field","obj":{"kind":"var","name":"out"},"field":"push"},
      "args":[{"kind":"binop","op":"*","left":{"kind":"num","value":2},"right":{"kind":"var","name":"k"}}]},"line":31},
    {"kind":"assign","target":"k","value":{"kind":"binop","op":"+","left":{"kind":"var","name":"k"},"right":{"kind":"num","value":1}},"line":32}],
   "line":28},
  {"kind":"return","value":{"kind":"var","name":"out"},"line":34}],
 "line":23}
```

A minimal module wrapper:
`{"file":"foo.py","typeDecls":[],"externs":[],"constants":[],"functions":[ … ],"classes":[]}`.
The Python frontend may write `"tsType":"int"` instead of `"number"`. Both
parse to `{"kind":"int"}`, but the `Ty` is what counts.
