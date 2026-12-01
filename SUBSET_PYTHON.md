# LemmaScript for Python: the supported subset

This document lists which Python the Python frontend accepts and what each construct means in the verification model. It mirrors [SUBSET.md](SUBSET.md), the TypeScript subset, and gives each row's TypeScript counterpart.

Getting started is in [python/README.md](python/README.md), and runnable examples are in [python/examples](python/examples).

## The idea in one minute

You write ordinary, fully type-annotated Python and add `#@` comments that state what the code must do. The frontend translates the code into LemmaScript's intermediate representation (Raw IR). The existing engine then turns it into Dafny, and Dafny proves the code meets its contract.

```python
def clamp(x: int, lo: int, hi: int) -> int:
    #@ requires lo <= hi
    #@ ensures lo <= result <= hi
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x
```

The function body is plain Python that runs unchanged. The `#@` lines are comments, so Python ignores them at runtime and the prover checks them.

**Why a subset.** Untyped Python is ambiguous: what `a + b`, `x[i]` or `if x:` means depends on runtime types, and classes can redefine operators. The subset removes that ambiguity in three ways:

- **Static types everywhere.** Every parameter, return and local has a static type, so each construct has exactly one meaning.
- **Python's meaning, not JavaScript's.** Each construct lowers to IR that means exactly what the Python means. Where the engine's defaults are JavaScript's, the frontend says so explicitly; for example, `%` lowers to floored modulo and `if n:` becomes `n != 0`.
- **No approximations.** Anything outside the subset is rejected with a `file:line` error, never approximated.

A differential harness backs this up. It runs the original Python against the compiled Dafny model on generated inputs (see [python/README.md](python/README.md)).

**Status legend.**

- ✅ **supported:** the construct has a golden `.dfy.gen` test, passing differential tests and a verified example. "differential: pending" marks a construct whose golden and example verify but whose differential tests have not landed yet.
- 🚧 **planned:** the milestone is noted, e.g. `M2`.
- ❌ **excluded:** rejected by design.

## Types

| You write | Modelled as | TypeScript counterpart | Status |
|-----------|-------------|------------------------|--------|
| `int` | unbounded integer: Python ints never overflow, so this is exact | `number` (unbounded only by assumption) / `bigint` | ✅ |
| `bool` | `bool`. Mixing it with `int` arithmetic or `==` (`True + 1`, `1 == True`) is rejected | `boolean` | ✅ |
| `#@ type n nat` | non-negative integer. On a parameter it is a precondition (`n >= 0`) | `//@ type n nat` | ✅ |
| `list[T]` | sequence, with value semantics under the aliasing rule below | `T[]` | ✅ |
| `tuple[A, B, …]` | tuple of fixed arity (two or more), also when homogeneous: `tuple[int, int]` is not a list | `[A, B]` (TS folds `[number, number]` into `number[]`) | ✅ (differential: pending) |
| `@dataclass(frozen=True)`, `NamedTuple`, `TypedDict` (total) | record datatype; fields in declaration order | `type R = { … }` | ✅ (differential: pending) |
| `Enum` (plain), `Literal["a", "b"]` | enum datatype of member names / string values | string-literal union | ✅ (differential: pending) |
| union of frozen dataclasses (`Shape = Circle \| Square`) | sum datatype, dispatched by class | discriminated union | ✅ (differential: pending) |
| `Optional[T]` / `T \| None` | option; `None` is the absent value | `T \| undefined` | ✅ (differential: pending) |
| `tuple[T, ...]`, `IntEnum`/`StrEnum`/`Flag`, mutable dataclasses, classes with methods, `Optional[Optional[T]]` | — | — | ❌ (M3: rejected) |
| `dict[K, V]`, `set[T]` | map, set. Iteration order is treated as arbitrary, which is sound | `Map`, `Set` | 🚧 M4 |
| `str` | string of Unicode scalar values (no lone surrogates) | `string` | 🚧 M4 |
| `float`, `complex`, `Any`, `object`, `bytes`, `TypeVar`, `Protocol` | — | — | ❌ (`float` rounds, `Any` is untyped) |

## Operators

| Python | Meaning in the model | TypeScript counterpart | Status |
|--------|----------------------|------------------------|--------|
| `+ - *`, unary `-`/`+`, `< <= > >= == !=` | exact integer arithmetic and comparison | same | ✅ |
| `a // b` | floor division (rounds toward −∞); `b == 0` must be proven impossible | `Math.floor(a / b)` | ✅ |
| `a % b` | floor modulo (the result has the sign of `b`); `b == 0` must be proven impossible | — (JS `%` truncates) | ✅ |
| `a ** k`, literal `k` from 0 to 4 | repeated multiplication | — | ✅ |
| `a < b <= c` | `a < b and b <= c`. The middle operand must be a name or literal | — | ✅ |
| `and`, `or`, `not`, `x if c else y` | boolean logic with Python truthiness. `and`/`or` in a value position need `bool` operands | `&&`, `\|\|`, `!`, `?:` | ✅ |
| `abs`, `min`, `max`, `bool(x)`, `int(x)` on int | exact | `Math.abs/min/max` | ✅ |
| `a / b` | — | `/` (real division) | ❌ (produces a float; use `//`) |
| `is`, `is not` | against `None` (strict test of the absent value), and between members of one enum | `=== undefined` | ✅ (differential: pending) |
| `==`, `!=` on records, enums, `Literal` values, tuples, optionals | structural equality, between values of the same type (an optional also against its payload: `None == 3` is false). `x == None` is rejected: write `x is None` | `===` (structural for this frontend) | ✅ (differential: pending) |
| `in`, `not in` on lists | membership | `.includes` | ✅ (dicts, sets, strings: M4) |
| `xs[i]`, `xs[i] = v` | Python's range, `-len(xs) <= i < len(xs)`, must be proven; a negative index counts from the end. An index that may be negative reads as `i if i >= 0 else len(xs) + i` (so `xs[i - 1]` with `i == 0` is the last element); one known to be non-negative (a literal, `len(…)`, a `nat`, a counter from a non-negative start) reads directly. In specs an index must be proven non-negative | `xs[i]` | ✅ (differential: pending for non-literal negative indices) |
| `t[k]` on a tuple, `a, b = t` | `k` an integer literal (negative counts from the end); unpacking binds new names only | `t[0]`, `const [a, b] = t` | ✅ (differential: pending) |
| `xs[a:b]`, `xs[a:]`, `xs[:b]` | Python's clamping slice (no step) | `slice` under `safe-slice` | ✅ |
| bitwise `& \| ^ ~ << >>` | — | `&`, `\|`, `<<`, `>>` | 🚧 later |

**Truthiness** follows Python, and every condition is made explicit:

- `if n:` on an `int` means `n != 0`.
- On lists, `if xs:` means `len(xs) > 0`. This differs from JavaScript, where `[]` is truthy.
- Dataclass instances, enum members, `Literal` values and tuples are always true. A NamedTuple or TypedDict is true when it has a field.
- `if x:` on an `Optional[T]` means `x is not None` only when every `T` is true (a record, an enum, a tuple). On `Optional[int]` it is rejected (`0` is false too): write `x is not None`.

## Statements and control flow

| Python | TypeScript counterpart | Status |
|--------|------------------------|--------|
| `x = e`, `x: T = e`, `x += e` (also `-=`, `*=`, `//=`, `%=`) | `let`, `const`, `x += e` | ✅ |
| `if` / `elif` / `else`, `return`, `pass` | `if` / `else if` / `else`, `return` | ✅ |
| `raise …`, `assert c`: modelled as unreachable, so the proof must show they never fire | `throw new Error(…)` | ✅ |
| calls to functions in the same module (positional arguments) | function calls | ✅ |
| `while` with `#@ invariant` / `#@ decreases` | `while` | ✅ |
| `for i in range(a, b)`, `for i, x in enumerate(xs)`, `for x in xs` | `for (let i…)`, `for (const x of xs)` | ✅ (range step: later) |
| `break`, `continue` | same | ✅ |
| recursion with `#@ decreases` | same | ✅ |
| list comprehensions (one `for`, optional `if`), `all`/`any`, `len`, `min`/`max` of a list | `.map`, `.filter`, `.every`, `.some` | ✅ (`sum`: later) |
| `match` on an enum, a `Literal` type or a union of dataclasses: value patterns (`Color.RED`, `"a"`), class patterns whose sub-patterns are capture names or `_` (`Circle(r=r)`, `Rect(w, _)`), `\|`, and `case _` | `switch` on a discriminant | ✅ (differential: pending) |
| `xs.pop()` as `x = xs.pop()` or a statement; Python's `IndexError` on `[]` must be proven impossible | `xs.pop()!` | ✅ (differential: pending) |
| imports across modules, `#@ extern` | cross-file calls, `//@ extern` | 🚧 M5 |
| `try`/`except`, `with`, `global`/`nonlocal`, nested functions, classes with methods, generators, `async`, `lambda` outside builtins, default/keyword/`*args` parameters | — | ❌ |

**Scoping.** Python variables are function-scoped, but the model's are block-scoped. So a variable must be first assigned at a level that encloses every use. For example, write `y = 0` before an `if` that sets `y` in each branch.

No binding may shadow another. A comprehension variable, quantified variable or ghost may not reuse a name visible where it is bound (`[x for x in x]` is rejected). Python also keeps a comprehension variable apart from a module function of the same name, and from a local bound elsewhere in the function. In those cases the model renames the variable (`[f + 1 for f in f(xs)]` binds `f2`), so the generated Dafny shows the new name.

**Must return.** A function with a non-`None` return type must return or raise on every path. Python would silently return `None`, which the model could not represent. A `match` counts as returning only when some case always matches (`case _`, or cases covering every member or class) and every case returns: Python falls through a `match` that matches nothing.

## Records, enums, unions and optionals (M3)

Classes and type aliases come before the first function. A **record** is a `@dataclass(frozen=True)` (no other options, no defaults, no methods, no bases), a `NamedTuple`, or a total `TypedDict`; field names may not start with `_`. Records are values: `P(a, b)` and `P(f=a, g=b)` build one (every field exactly once), `p.f` (or `d["f"]` for a TypedDict) reads a field, and `dataclasses.replace(p, f=v)` copies a dataclass with fields changed. Field assignment is rejected (frozen dataclasses raise, and the model has no in-place record update). NamedTuple indexing and unpacking, and comparison with plain tuples, are not supported yet.

An **enum** is a plain `Enum` whose members are distinct `int`/`str` literals or all `auto()`; a repeated value would make Python alias two members, so it is rejected. A member is identified by its name: `.value` and `.name` are not supported yet. A **`Literal`** type takes string values only, each starting with an ASCII letter (they become constructor names); a string literal is accepted wherever such a type is expected, and `str` itself is M4. An inline `Literal[...]` reuses an alias with the same values, or gets a generated name (`Literal_a_b`).

A **union** `Shape = Circle | Square` (also `Union[...]`, `TypeAlias`, or PEP 695 `type`) has frozen dataclasses as arms. Python dispatches on the class, so the model tags each value with its class (a synthetic `__lsc_class` field that never reaches the Dafny text) and `isinstance(s, Circle)` tests that tag. An arm belongs to one union and is never a standalone type: `Circle(1)` is a `Shape`, and a parameter is annotated `Shape`, not `Circle`. A field of a union value is readable only where the value is narrowed to one arm.

**Narrowing.** `x is not None` / `x is None`, `isinstance(u, C)` and truthiness of an always-true optional narrow a variable or a field path (`p.f`) in:

- the branches of `if`/`elif`/`else`, `while` bodies, and conditional expressions;
- the later operands of `and` (after a true test) and `or` (after a false one), and the conclusion of `==>` in specs;
- the rest of a block after an early exit (`if x is None: return …`) or an `assert`;
- a `match` case on the subject. In the `else` of `isinstance`, a union narrows only when a single arm remains.

A narrowing ends where Python could see a different value. That is any assignment to the variable, also in a nested block, and any loop that assigns it (the narrowing does not hold at the top of the next iteration). The engine checks every unwrap independently, as a destructor or `Option` precondition.

`None` is the engine's `undefined` sentinel, and `is None` is a strict test against it. `Optional[Optional[T]]` is rejected, because Python cannot tell its two `None`s apart.

**Aliasing.** Python lists, dicts and sets are shared references, while the model treats them as values. The following keep any sharing invisible:

- Only locals built from fresh values may be modified in place.
- Such a local may not be stored or passed anywhere a second reference could observe the change. Building a record, a tuple or an `Optional` from it stores it (`P(xs)`, `(xs, 1)`), and a list read out of one (`ys = p.xs`) is not fresh.
- Parameters are never modified in place. Copy into a new variable first, e.g. `ys = list(xs)`.
- A loop variable over a list of lists refers to the inner list, so it is never modified in place. Nor is a list element that is itself a list: `xs[i] += ys` extends the inner list in place.
- Python iterates the list object it got at loop entry. Two rules keep the model in step:
  - a list being iterated may not be modified in place;
  - a loop over a variable may not reassign that variable.

  A loop over any other expression (`for x in xs[:]`) iterates a snapshot.
- Nested loops may not share a loop variable.

The engine also checks this independently: it rejects an in-place change to a list while another live variable may refer to it (a *live-alias mutation*). A copy (`list(xs)`, `[x for x in xs]`) counts as a new list. The engine's check is conservative in one case the rules above allow: a loop over an element of a list (`for x in grid[i]`) may not modify `grid`. Iterate a copy instead: `for x in list(grid[i])`.

## The annotation layer

Annotations are `#@` comments at the start of a function body, before or after its docstring. Loop annotations go at the start of the loop body.

| Annotation | Meaning | Status |
|------------|---------|--------|
| `#@ requires P`, `#@ ensures P` | precondition and postcondition; `result` is the return value | ✅ |
| `#@ verify` | opt-in mode: once any function has it, only marked functions are verified | ✅ |
| `#@ pure`, `#@ type x nat`, `#@ contract …` | as upstream | ✅ |
| `#@ backend dafny`, `#@ option key value` | file-level, before the first statement | ✅ |
| `#@ invariant P`, `#@ decreases E`, `#@ done_with P` | loops and recursion | ✅ |
| `#@ assert P`, `#@ ghost x: T = E`, `#@ ghost x = E` | statement-level proof hints | ✅ |

**Spec expressions** are Python expressions, with Python semantics, plus a few extensions:

- `A ==> B` (implies) and `A <==> B` (if and only if). Both bind looser than `or` and are right-associative.
- `result`, the return value. It is only allowed in `ensures`, and a parameter named `result` is rejected.
- Calls to functions in the same module. Calls to ghost functions defined only in the `.dfy` proof file pass through to Dafny.
- Quantifiers: `forall(k, P)` / `exists(k, P)` with an optional binder type, `forall(k: int, P)`, and bounded `all(P for k in range(a, b))`.

Specs are parsed with Python's own parser and lowered by the same code as function bodies. So `%`, `//` and truthiness mean the same thing in a contract as in the code.

## Trust assumptions

These assumptions are stated explicitly rather than modelled:

- **Recursion depth.** Python stops deep recursion with `RecursionError` (by default after about 1000 nested calls). The model has no such limit, so a proof about a recursive function holds for inputs within Python's recursion limit.
- **No monkeypatching.** Verified code calls the module's functions as defined in the file. Replacing them at runtime from other code (`mod.f = ...`, `setattr`, `globals()`) is outside the model. Within the file, the frontend rejects every way to rebind them: import aliases, `import *`, local assignments to function or builtin names, and bindings in the `__main__` block.

- `#@ type p nat` on a parameter is a precondition: the proof covers only `p >= 0`.
- **Record values are exactly their declared class.** A value of a dataclass or NamedTuple type is an instance of that class, not of a subclass defined elsewhere: a subclass instance would pass `isinstance` and `match` as its base class but compare unequal to it. A `TypedDict` value has exactly the declared keys: a dict with extra keys would compare unequal to one built from its fields.
- From M4, verified code assumes no string contains a lone surrogate.
- `assert` is modelled as always on: it must be proven never to fire. Under `python -O` it is removed, which cannot change a verified result.
