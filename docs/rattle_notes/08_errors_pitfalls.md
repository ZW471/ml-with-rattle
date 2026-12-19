# 08 — Compile errors, runtime aborts, limits and pitfalls when writing Rattle without proofs

Source: read-only checkout at `$RATTLE`.
Paths below are relative to that root (`rattle/...` = compiler + library + docs + tests, `skills/rattle/...` = the skill).
Everything here is from the source tree (docs, test `.stderr` files, library and compiler source); nothing was run.
Where docs and source disagree, the source is quoted and the disagreement noted.

---

## 1. What an unproved build checks, and what it skips

- Two ways to skip proofs (`rattle/docs/GUIDE.md` "Setting up a crate"; `rattle/README.md` "Building without proofs"):
  - Bazel: `proved = False` in a `rattle_binary`/`rattle_library`. "skips its proofs and its dependencies' proofs, and a verified crate can't depend on it."
  - CLI: `rattle build --unproved ...`, which "works without Bazel, and supports `--incremental` and `--watch`".
  - "Rattle makes no guarantees for these builds, even for safe code" / "even safe code can corrupt memory" (README line 42).
- CLI syntax (README lines 44-50, `rattle/compiler/cli/src/arguments.rt:37-40`):
  ```sh
  bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}
  build/rattle build --unproved --crate-name bank --output build/bank \
      --library-crates core,os,access,heap,global,alloc,std \
      $(for c in core os access heap global alloc std; do echo $c=bazel-bin/library/$c/$c.rti; done) \
      bank=tests/first_programs/bank/src/main.rt,core,std
  ```
  Each crate is `NAME=ROOT_OR_RTI,DEP,DEP...`. `--incremental` "run[s] again for each line of its standard input ... prints `ok` or `failed` after each build"; `--watch` does the same on file changes; `-O3` "takes neither `--incremental` nor `--watch`" (`arguments.rt:481`). `build` and `link` refuse to write an executable without `--unproved` (message contains "needs `--unproved`", `rattle/tests/unproved/refusals.sh:24-33`); `verdict` refuses `--unproved`.
- Reserved crate names: `core os access heap global alloc std` are "only a crate in `--library-crates`" (`refusals.sh:38-43`); `''`, `_`, `1a`, `self`, `crate`, `super`, `extern` are refused as crate names (`refusals.sh:81-83`). The Bazel rule's `name` is the crate name "up to the first dot" and must be an identifier (`REFERENCE.md` "A crate").
- With `cc_deps` (any FFI): `rattle/bazel/rules.bzl:485` — `fail("%s calls foreign code, so it needs either foreign `axioms` or `proved = False`")`. So the CUDA shim forces `proved = False` on the binary anyway. `cc_deps = []` is enough for libc (`rattle/compiler/backend/abi/ffi/README.md` "Building").
- What an unproved build STILL enforces: parsing, name resolution, type checking, trait resolution, pattern exhaustiveness, borrow checking, linearity (lost values), constant evaluation, size/depth limits, test syntax ("A syntax error in a test fails even an unproved crate's build", `rattle/tests/runner/README.md` "Limits"). The prover steps (`contracts`, `theorem`, `verdict`) are what `--unproved` skips: `rattle/compiler/backend/README.md:52` "This is the fastest clean build. It checks no proof, so no theorem covers it."
- A few refusals exist ONLY in proved builds, so they will not bite us: "Only a proved build refuses that, with 'beside a clause, each parameter must be a name or `_`'" (`rattle/docs/MACROS.md`); "A constant at the root with a variant's name ... in a proved build" (`rattle/tests/dialect/README.md` Limits).
- Dev build (default) vs O3: `o3 = True`, `whole_program = True` in the rule; `fuel` bounds a dev build's specializing; Bazel's `_DEFAULT_FUEL = -1` (`rattle/bazel/rules.bzl:47,97`) passes no `--fuel`, so the compiler default 1024 applies (`arguments.rt:92`). The standard library's objects are prebuilt at O3 for unproved programs (`backend/README.md:56`): "so its code is fast whatever the level of an unproved program's own".
- Unproved test programs "have no verdict, so run them only in a sandbox" (`backend/README.md` "Unproved tests") — i.e. a bug can scribble memory; nothing catches it.
- `rattle interpret MIR...` exists (`arguments.rt:27`) and `program_test` runs each test program through it too, but it is a compiler-side tool on Linux; not a substitute for a build.

---

## 2. How compile errors are reported, and how to grep them

Format (every `rattle/tests/errors/**/*.stderr`):
```
error: <message>
 --> FILE:LINE:COL
  |
L | <source line>
  |     ^^^^
note: the borrow is at FILE:LINE:COL        (optional, same shape)
note: in the macro call at FILE:LINE:COL     (for errors inside expansions)
note: you may mean `std::collections::HashMap`   (for unknown names)

found N errors
```
- Columns are 1-based; the caret spans the offending expression. Several passes report together, "in source order" (`rattle/tests/errors/bodies.rt` header comment: "Each function fails in a different pass, and all are reported in source order").
- Multi-crate builds report "The first crate with an error" (`refusals.sh:102-108`), on any thread count.
- Some errors have no location: `error: can't read ./absent.rt: No such file or directory (os error 2)` (`errors/modules/missing_module.stderr`), `error: the module in ./X.rt is declared twice, or its path has the same hash as another's`.
- Grep: `grep -E '^error|^ *-->' build.log` for code errors; the skill recommends `grep -E '^error|^    goal'` for proof output (`skills/rattle/SKILL.md` "The loop"), irrelevant when unproved.
- Message wording is in `rattle/compiler/cli/src/messages/compile.rt` (code errors) and `rattle/compiler/cli/rattle/src/sources.rt` (crate-level and proof errors). Error texts are plain English, never Rust's `E0xxx` codes; there are no warnings and no lints ("There are no lints, so in any file `allow`, `deny`, `forbid` and the like are erased too", `rattle/tests/dialect/README.md` "Conditions").
- O3/dev builds print "a note for each try that is set aside"; `--notes` names each function a pass gave up on (`backend/README.md:66`).

---

## 3. Choosing the dialect: `.rs` file vs `#![dialect(Rust)]` in a `.rt` file

`rattle/tests/dialect/README.md` (340 lines) is the authority. Key facts:

- `#![dialect(Rust)]` at the top of a module (inner attribute) makes it and its submodules the Rust dialect: "integer overflow, division by zero, a shift that is out of range and a bad index all panic, and a panic aborts. A cast between integers truncates, and one from a float to an integer saturates. A float may be a NaN, and types are dropped with no `derive`."
- A `.rs` file is in the dialect with no attribute. `mod name;` finds `name.rt`, `name.rs` or `name/mod.rs` — "it is an error to have two". `#[path]` in `.rs` must stay "inside the folder of the crate's root" and what it names is read as `.rs`.
- A `.rs` file cannot carry any contract, ghost code, `#[total]`, `#[never_panics]`, `#![dialect(..)]`, `#![tactic]`:
  `error: a `.rs` file can't have a contract or ghost code; rename it to `.rt` and add `#![dialect(Rust)]`` (`errors/dialect/rs_contracts.stderr`), `error: a `.rs` file's name already picks its dialect` (`rs_attributes.stderr`).
- `.rs` root ⇒ the crate is unconfined ⇒ `println!`/`panic!` print. A `.rt` root with `#![dialect(Rust)]` is unconfined too: `rattle/tests/first_programs/bank/src/main.rt` has `#![dialect(Rust)]`, no `#[unconfined]`, and calls `println!` (lines 78-87). (The setting `unconfined_by_default` applies "in a crate's root" of the dialect, settings table in the dialect README.) A plain-Rattle root needs `#[unconfined]` on `main`, which then "can promise nothing".
- In `.rt` files, `ghost`, `requires`, `ensures` (and `gen`) are keywords: `error: `requires` is a keyword in a `.rt` file, so it can't be a name` (`errors/modules/contract_words.stderr`). In `.rs` they are ordinary names. So a tensor library with a method called `requires(...)` or a field `ghost` only compiles in `.rs`.
- `cfg`: in `.rt` only `cfg(test)` exists: `error: outside a `.rs` file, the only condition is `cfg(test)`` (`errors/tests/conditions.stderr`). `.rs` has `cfg`, `cfg_attr`, `cfg!`; `debug_assertions`/features come from the rule (`debug_assertions = False`, `crate_features`). `#![cfg(test)]` on a crate root or a `cfg` that would remove certain items: `error: a `cfg` can't leave this out`.
- `env!`/`option_env!` read only the rule's `crate_env`: `error: the build gives no variable of this name, as with `--env`` (`errors/bindings/missing_variable.stderr`).
- Editions: a `.rs` file gets 2024 unless `crate_edition` says otherwise; "`#![no_std]` changes nothing".
- Mixing: a `.rt` submodule of a `.rs` file is plain Rattle "unless that has the attribute"; a dialect module can call plain-Rattle items and vice versa, but Rattle's linear types stay linear in the dialect (section 4.1).
- Dialect-only library pieces: `std::sync::mpsc`, the dialect's `Mutex/RwLock/Condvar/spawn/scope` whose `lock()`/`join()` return `Result`s that are always `Ok` ("A panic aborts" — `rattle/library/std/src/lang/rust/thread.rt:20-21`), `Builder::name`, `JoinHandle::is_finished`. Plain Rattle's `lock()`/`join()` return the value directly, "so `lock().unwrap()` ... apply to the value itself" (`rattle/library/std/README.md` "Threads and locks").
- Dialect spawn bounds (`lang/rust/thread.rt:24-28`): `F: FnOnce() -> T + Unconditional + Send + 'static, T: Send + Drop + 'static` — the dialect adds `Unconditional` and `Drop` implicitly to your `<F: FnOnce()>` bounds (settings table), so Rust-style bounds compile.

**Recommendation:** put the whole library in `.rs` files. Only make a `.rt` file if you need a contract or a mark. `#[inline]`/`#[inline(always)]`/`#[inline(never)]` and `#[cold]` are ordinary attributes (`rattle/compiler/resolve/src/attributes.rt:26,131`) and appear in `.rs` dialect tests (`rattle/tests/dialect/dyn_ids/src/main.rs`); marks such as `#[total]`/`#[never_panics]`/`#[unconfined]` count as contracts and are refused in `.rs`.

---

## 4. Catalog of compile errors a Rust programmer will hit

### 4.1 Linearity and drops (still enforced in the dialect for types from plain Rattle)

| Message (exact) | Cause | Fix |
|---|---|---|
| `a value that can't be dropped is lost here; pass it on, or give its type `Drop` by a derive or a bound` + `note: the value is at ...` | A linear value (plain-Rattle struct/enum, a `T` with no `Drop` bound, a `Box<dyn S>` without `+ Drop`, a closure param) goes out of scope. In the dialect this appears only for values of types declared in plain-Rattle modules or for params of plain-Rattle traits (`errors/dialect/dialects.stderr`, `errors/bodies.stderr:25`). | Keep all types in dialect modules (they are implicitly `Drop`); otherwise `#[derive(Drop)]`, `T: Drop`, `Box<dyn S + Drop>`, `impl Fn(u8) + Drop`. |
| `the field `0` of `InAField` doesn't implement `Drop`; give its type that by a derive or a bound, even if it derives `Copy`` | Dialect struct holds a plain-Rattle linear type. | Same. |
| `in this dialect every type is `Drop`, so an impl can't have this bound` | `impl<T: Drop> A for T {}` in dialect (`errors/dialect/drop_bound.stderr`). | Drop the bound. |
| `error: `Ticket` doesn't implement `Drop`` on `MaybeUninit::new(first)` / `room.write(..)` | `MaybeUninit`'s `new`/`write`, `Box::into_raw`, `leak` ask for `Drop` so nobody loses a linear value (`errors/operations/rooms.stderr`, `std/README.md`). | Dialect types are fine. |
| `this needs an `unsafe` block` on `mem::forget_linear(x)` / `operations::forget(x)` | `forget` is unsafe in Rattle (`errors/operations/forget.stderr`). | `ManuallyDrop`, or just drop. |
| `this impl lacks `core::future::Future::finish`` | Plain-Rattle `Future` impls need `finish`; the dialect writes `fn finish(pin self) {}` for you (settings table). | Stay in the dialect. |
| `a reference is `Drop`, so calling your own `fn drop(self)` through one finds `Drop::drop`, and is refused` | Dialect README "Gotchas in lookup". | Rename your consuming method (`finish`, `into_inner`). |

Other drop rules that remain (`REFERENCE.md` "A type is linear unless it has `Drop`"): "Nothing can move a field out of a type with a destructor, so use `mem::take`, an `Option` or `ManuallyDrop`"; "A `for` loop drops its iterator"; "A `match` uses up a linear enum only if each arm takes its linear fields".

### 4.2 Borrowing and lifetimes (stricter than rustc in a few places)

| Message | Example / cause | Fix |
|---|---|---|
| `this is borrowed while it is mutably borrowed` + `note: the borrow is at` | `&mut bytes[..bytes.len()]` (`errors/indices.stderr:47`) — Rattle has no two-phase borrow here. | `let n = bytes.len(); &mut bytes[..n]`. |
| `this is assigned while it is borrowed` | `items[0] = *item` inside `for item in items.iter()`; `slice[0] = 1` while `if let [first, ..] = slice` binding alive (`errors/patterns.stderr:22`). | Same as Rust. |
| `a borrowed value doesn't live long enough` | Returning `&local`; iterator chain over a local array returned (`errors/iteration.stderr:47`). | Own the data. |
| `a lifetime may not live long enough` | `Holder::<'static>(short)`, `impl Copy + 'static` capturing a `&u8` (`errors/lifetimes/lifetimes.stderr`, `errors/impl_trait/bodies.stderr`). | Drop the `'static`. |
| `can't move from behind a reference or a pointer, or out of a static or an array` | `if let &[only] = slice` with `Box` elements; `let taken = rest` in a guard. | Borrow (`ref`, `&`). |
| `this value may have been moved` + `note: the move is at` | Re-using a `Range` after `for _ in range`; `let [first, _] = array; let [_, second] = array;` ("A pattern that moves one element moves them all", dialect README Limits). | Clone the range; destructure once. |
| `this place isn't mutable` | Writing through a `DerefSlice` type that only has `deref` (`errors/indices.stderr:35`). | Implement `DerefSliceMut`/`IndexMut`. |
| `this closure captures `tally`, but `&Tally` doesn't implement `Send`, since `Cell<u32>` doesn't implement `Sync`` | Spawning a closure that captures a `Cell`/`Rc` (`errors/dialect/causes.stderr:77`). | Use atomics/`Arc<Mutex>`. |
| `this closure changes what it captures, so it isn't `Fn`` | Passing an `FnMut` closure where `Fn` is needed. | Same as Rust. |
| `a generic type may not live long enough` (first word of a struct) | `&'a I::Item` inside a `dyn`/cell/fn pointer field (`rattle/compiler/borrowck/README.md` "Corner cases"). | `where I::Item: 'a`. |

Box-specific limits (dialect README "Limits"): moving a field out of a `Box` "empties the box"; two borrows of two fields of a `Box` are restricted — "`let value = &mut *boxed;` avoids these". Closures that capture a whole struct and write through a `&mut` in it need the closure variable to be `mut`.

### 4.3 Types, inference, traits

| Message | Cause | Fix |
|---|---|---|
| `expected `u8`, found `bool`` / `expected `&u8`, found `u8`` | Plain type mismatch; comparisons need both sides the same reference level (`errors/traits/comparisons.stderr`: `left == right` with `&u8` vs `u8`, `&[u8]` vs `&[u16]`, `&str` vs `&[u8]`). | Deref/borrow explicitly. |
| `this operator doesn't apply to `&[u8]`` | `*left == right` on slices. | Compare `left == right` as references. |
| `this needs a type annotation` | `None == None`, `Dot.into()` into `Box<_>`, `plant::<Option<_>>()`. | Write the type. |
| `types that a generic bound suggests but doesn't force aren't supported yet` | `byte == Default::default()`, `0.1 * 3u8.into()`, `give::<T, _>(1)`, even `let _ = [1; N][0]` (`errors/guesses.stderr`). Inference does not pick a type from a sole impl. | Write the type/turbofish; use `u8::default()`. |
| `a type or a bound here is circular, or too large or deep for `--search-depth`` | Recursive trait bounds. | Simplify; `--search-depth` default 128. |
| ``Deref` and `Fn` for pointers, and some operators' impls for numbers aren't supported yet` | Calling a method that needs those blanket impls. | Call explicitly. |
| `neither the trait nor the type is from this crate` | Orphan rule: `impl<T> Mul<ReadOnly> for T`, `impl Clone for Option<Square>`, `impl Copy for &mut dyn X`. | Newtype. |
| `this impl applies to some of the same types as `app::impl-...`` | Overlap, e.g. `impl Computed for [u8; 3]` and `for [u8; THREE]`; `impl IntoIterator for Square` beside the blanket `impl-IntoIterator-for-I` (`errors/traits/final_methods.stderr:33`). Note: implementing `IntoIterator` for your own type collides with the blanket impl for iterators if your type is also an `Iterator`. | Don't implement both `Iterator` and `IntoIterator` for one type. |
| `delete this override: the trait's method is `final`, as is any provided one that is `async` or returns `impl Trait`...` | Overriding `clone_from`, `fold`, etc. "An iterator can override only `size_hint`, `nth`, `nth_back`, `count` and `last`" (`REFERENCE.md` Other rules). | Remove the override. |
| `this impl lacks `app::Shape::area`` / `this member's type isn't that of `app::Shape::area`` | Missing/mismatched trait member. | — |
| `the trait has no such member` | Adding `fn drops_nothing()` to an `impl Drop`. | — |
| `this type or trait has no member `default`` | `T::default()` with no `T: Default` bound (`errors/traits/unwritten_bounds.stderr`). | Add the bound. |
| ``derive(Default)` on an enum goes with `#[default]` on one unit variant` | — | — |
| `a supertrait, or the bound of an associated type, needs an impl of `Deref`` | `impl DerefMut` without `Deref` (`errors/traits/unmet_supertrait.stderr`). | — |
| `the field `0` of `Real` doesn't implement `Eq`` | `#[derive(Eq)] struct Real(f64)` — same as Rust. | `PartialEq` only. |
| ``u32` doesn't implement `Termination`` | `fn main() -> u32` (`errors/main.stderr`). `main` may return `()`, `!`, `u8`, `ExitCode` or `Result` (`std/README.md` IO). | `fn main() -> u8` or `()`. |
| `calls of `main` or of a test with a result, and pointers to them aren't supported yet` | Calling `main()` or `let p = main;`. | — |
| `a function's last parameter can't be a `Location`; use `#[track_caller]`` | — | — |
| `this calls an intrinsic that doesn't exist, or has another signature` | e.g. `operations::fetch_add` on a `u128` (`errors/operations/wide.stderr`); 128-bit atomics don't exist. | Use 64-bit atomics. |
| `a type parameter can't be `str`, a slice or a `dyn`, even with `?Sized`, so write that type in its place, or make the pointer the parameter` | `fn f<P: ?Sized>(p: &P)` called with `&[Note]` under bounds the reference can't meet (`errors/dialect/unsized_arguments.stderr`). | Take `&[T]` directly. |
| `this has no size, so it has to be borrowed` | `let all = *bytes;` through `DerefSlice`; `bytes[1..]` without `&`. | `&bytes[1..]`. |
| ``RangeTo<u32>` doesn't implement `SliceIndex<&[u8]>`` | Indexing with a non-`usize` range (`&bytes[..1u32]`). | Cast to `usize`. |
| `this needs an impl of `core::ops::index::IndexMut`` | `m[i] = v` with only `Index`. | Implement `IndexMut`. |
| `not supported yet: a `dyn` with more than 16 traits, counting `Drop`` | — | — |
| ``*mut u8` doesn't implement `Sync`` | `static SHARED: *mut u8 = ...` — no `static mut` in Rattle ("What is missing"). | `AtomicPtr`, `Mutex`, `thread_local!`. |
| `what this holds is too large or too deep to tell whether it is `Send` or `Sync`` | Deeply nested generic markers (`errors/limits/nested_markers.stderr` shows a 36-deep `S<S<..>>`). | Flatten. |
| `a reference can't have an impl of `Clone`` | `impl Clone for &mut dyn X`. | — |

Lookup gotchas (dialect README "Gotchas in lookup"): "a call takes the first method that fits, by Rattle's types and Rattle's library ... nothing warns of it yet". Library extras come before your trait's methods (`try_push` on `Vec`, `close` on `File`, `call`, `is`); "`clone` and `to_owned` copy a reference to a library type that lacks `Clone`"; `use std::vec::*` brings unchecked `at`/`extend_from_own` that shadow your own names "so an unproved build can read out of bounds" — avoid glob imports of `std::vec`, `core::slice`, `std::io`, `std::alloc`. "To be sure of one, call it through its trait, as `Trait::name(&value)`."

### 4.4 Patterns, matches, loops, iteration

| Message | Cause |
|---|---|
| `this `match` doesn't cover `Option::None`` / `... `Op::Sub`, `Op::Mul`, `Op::Div` and 2 more` / `this `match` has no arm for some values` | Non-exhaustive match (slice patterns count lengths). |
| `this pattern may not match` | `for 1 in 0..3 {}`; `Some(number) = value;` (destructuring assignment must be irrefutable). |
| `a slice's elements can be matched one by one, or borrowed with `name @ ..`` | `if let &[_, rest @ ..] = slice` — the `&` pattern would copy the rest. Write `[_, rest @ ..]` on the reference. |
| `a guard or an index can't change what it applies to` / `a guard can only read what a `ref mut` binding points to` | Side effects in match guards. |
| `a second `let` in the guard of this pattern with `|` isn't supported yet` / `a guard isn't supported where two separate `|`s may each match twice` | Guards + or-patterns. |
| `every alternative has to bind the same names, and agree on which are `mut`` | `(mut _kept, 5) \| (_, _kept)`. |
| `a constant in a pattern needs a type that derives `PartialEq`` | Written `PartialEq` impl, constant used as pattern. |
| `comparisons can't be chained` | `a < b < 3`. |
| ``RangeTo<i32>` doesn't implement `IntoIterator`` | `for _ in ..3`. |
| ``RangeFrom<u8>` doesn't implement `DoubleEndedIterator<Item = u8>`` | `(0u8..).rev()`. |
| ``Range<u64>` doesn't have the method `len` of `ExactSizeIterator`, since `u64` doesn't implement `CountedStep`` | `(0..3u64).len()` — only `usize`-ish ranges have `len()`. Use `usize` loop bounds. |
| ``Range<u8>` doesn't implement `Iterator<Item = &_>`` | `(0..3u8).copied()`. |
| `a variable that isn't `mut` is assigned twice` | Assigning the `for` variable. |
| `this variable may not have been assigned` | `match it {}` on an empty enum, in some positions (`errors/empty_match.stderr`). |
| `some fields are missing: `x` and `z`` / `this call takes 1 argument, but has 2` / `this pattern should have 1 part` | Arity. |

Dialect-specific: "`[value; 0]`, unless the value is `Copy` or a constant" is refused; "Leaving out the arm for a nested empty type" refused (`Result<u8, (Void, u8)>` needs an `Err` arm).

### 4.5 Constants and statics (constants are evaluated at compile time and refused if they fail)

| Message | Cause | Fix |
|---|---|---|
| `only a `const fn` can be called here, and no thread local can be used` | `static X: u8 = f();` where `f` isn't `const fn`; `(\|\| 3u8)()` in a static; `if let "a" = text` in a `const fn`; pointer methods in constants (`errors/bodies.stderr:27`, `errors/static_closure.stderr`, `errors/dialect/addresses.stderr`). | Make it `const fn`, or compute at run time (`LazyLock`, `OnceLock`). For another crate's `const fn` (e.g. `AtomicUsize::new(0)`, `Mutex::new`) set `const_eval = True` in the rule (`GUIDE.md`). |
| `computing this constant aborts, as an overflow or a bad index does, in `app::doubled`` / `computing this constant faulted: Overflow` / `faulted: IndexOutOfRange` / `faulted: UseAfterFree` / `faulted: PointerAsNumber` | The constant's body panics/overflows/misbehaves (`errors/dialect/constants.stderr`, `waiting_constants.stderr`). | Fix the arithmetic. |
| `computing this constant panics or allocates` | `const X: u8 = stop(...)`, `const _: () = assert!(..)` that fails, a `const` block holding `Option<String>`. | No heap in constants. |
| `computing this constant makes a NaN, whose bits could differ at each use; make the NaN in a constant of its own` / `computing this constant faulted: NanResult` | `const N: f32 = f64::NAN as f32`, `0.0/0.0` in a const (`nan_constant.stderr`, `repeated_nan.stderr`). | Use `f32::NAN`; compute NaN-producing values at run time. |
| `computing this constant runs the destructor `app::impl-Drop-for-Loud::drop`` | A const that drops a value with a written `Drop`. | — |
| `a constant can't depend on a generic parameter, except to forward a bound's constant, or its impl's const parameter (a `usize` in a trait's impl)` | `const COUNT: usize = [0u8; T::COUNT].len();`, `const MASK: usize = N - 1`, `const { assert!(N > 0) }` (`constants.stderr:26`, `const_blocks.stderr:9`). | Make it a function (`fn mask() -> usize { N - 1 }`). |
| `a `const` block can't use a variable from outside it` | `const { number }`. | — |
| `closures, and pointers to functions with a `pin` parameter or over 16 parameters, in a length, a const argument, a discriminant or a generic function's `const` block aren't supported yet` | `const { \|\| 1 }`. | — |
| `a static's value must be made of literals and constructors` | `#[thread_local] static` with computed value. | Use `thread_local!`. |
| `computing this constant reads a static that holds a cell, in `app::first_count`` | — | — |
| `interpreting this needs more room for the parts of one value than `--max-interpreted-elements` allows` | `static MARKED: [u8; 1 << 29] = marked();` (16,777,216 elements default). | Build large tables at run time (`vec![0; n]`), or `[0; 70_000]`-style repeats which are fine. |
| `this uses a type that is too large, nests too deeply or holds too many others` | `[[u64; 4e9]; 4e9]`, `static NOTHING: Option<Huge>` (`errors/limits/*.stderr`). | — |
| `expected a constant of the const parameter's type, or a `usize` for a length` / `this number doesn't fit in `u8`` | Const generics given wrong type. | — |

Also: "Each use of a constant that isn't a scalar, and has no loop or call, runs its body" (dialect README) — a chain of non-scalar constants can be exponential; `--max-constant-steps` default 10,000,000.

### 4.6 Modules, names, attributes, `cfg`, tests

| Message | Cause |
|---|---|
| `nothing named `HashMap` is in scope` + `note: you may mean `std::collections::HashMap`` | Missing `use`. `Ordering` suggests both `std::cmp::Ordering` and `std::sync::atomic::Ordering`. |
| ``Name` could mean more than one thing` / `this name could mean more than one thing` | Ambiguous import; a `macro_rules!` with the same name as a `#[macro_use]`d one (`errors/modules/hidden_macro.stderr`: `assert!` becomes ambiguous if you define a macro named `assert`). |
| `the name `twice` is already taken` | Duplicate item. |
| ``Secret` is less visible than the item that shows it` | Private type in a public signature. In the dialect: `private_in_interfaces` — "No error until code that can't name `P` calls `f`". |
| `a type here has `Key`, which is private` | Using another module's private type through a public fn. |
| ``#[test]` goes before a function of a module` | `#[test]` on a nested fn or in a body. |
| `a `cfg` can't leave this out` | `#![cfg(test)]` on the root, `#[cfg(test)]` on a tuple element / an expression. |
| `unknown attribute` / `this attribute can't go here` / `this attribute has the wrong form` / `this attribute goes inside a module, as `#![..]`` | `#[dialect(Rust)]` as outer attribute; `#![lang=..]`; `#![macro_export]` on a module; `#![total(derive)]`. |
| `ask for a tactic in proofs/, by exporting `default_tactic`` | `#![tactic(auto)]`. |
| ``r#` can't come before this word; it is for keywords such as `type`` | `let r#other = 1;` — raw identifiers only for real keywords; "A clause can't name what has `r#` in its name". |
| `only `core`, `alloc`, `os` and `std` can declare this` | `#[never_zero]`, intrinsics, lang items. |
| `two paths have the same hash` / `the module in ./X.rt is declared twice, or its path has the same hash as another's` | Item-path hash collision (rare; rename). |
| `a macro derives this, so the type's mark wouldn't cover it` | `#[total]` on a type with `#[derive(Debug)]` (proof-related). |

Test runner (`rattle/tests/runner/README.md`): each `#[test]` "runs in a process of its own, so an abort or a timeout fails only that test"; tests may return `u8`/`Result`; `#[should_panic(expected = "text")]` matches only in an unconfined crate; "Tests run on the default allocator"; "In a `.rt` file, `#[cfg(test)]` goes only on an item that isn't a macro's call"; "A test in the crate's root can't be called `main`".

### 4.7 FFI (for the CUDA/cuBLAS C shim) — `rattle/compiler/backend/abi/ffi/README.md`, `errors/foreign/*.stderr`

| Message | Cause | Fix |
|---|---|---|
| `what an `extern "C"` or `extern "Rattle"` block declares is assumed, so it must be `unsafe`` | `extern "C" {}` | `unsafe extern "C" { ... }` |
| `not supported yet: ABIs other than "C", "Rattle" and "Rust"` | `extern "system"` | `"C"` |
| `foreign code can't take or return this type` | Struct by value without `#[repr(C)]`; `&[u8]`/`&str`/`[u8; 4]`/tuples/`fn()`/`Option<*const u8>`/`&Point` (non-repr(C))/`-> &mut u8` (`errors/foreign/signatures.stderr`). Allowed: numbers, `bool`, `char`, raw pointers, references, `NonNull`, `extern "C" fn`, `Option` of the last three, `#[repr(C)]` structs with no `align`, enums with an integer `repr`. | Pass `*const f32` + `usize` (a slice param is "two of C's: its address and its length", but declare two parameters on the C side). |
| `an `extern` item can't be generic, except for a function's lifetimes` | `fn generic<T>(v: *const T)` | Monomorphic declarations (`*const f32`, `*const u8`). |
| `not supported yet: statics in `extern` blocks` | `static errno: i32;` | Wrap in a C getter. |
| `a function of an `extern` block can't have a body` / `a foreign function's parameter must be a name or `_`` | `fn changing(mut value: u8);` | — |
| `this needs a body or a value` | `safe fn main() -> u8;` | — |
| ``transparent` has to be the only `repr`, and all fields but one have to be `()` or `PhantomData`` | `#[repr(transparent, C)]` | — |

Rules: a foreign fn "is `unsafe` unless it is marked `safe`"; call imports in `unsafe {}`. `#[link_name = "..."]` renames; variadics must be declared once per argument list. Callbacks are `extern "C" fn`, which "implements no `Fn` trait"; "To pass a closure, give C the address of a `&mut dyn FnMut`". Exports: `#[unsafe(no_mangle)] pub extern "C" fn`. "An export with the name of one of libc's functions, like `close`, replaces it with no warning." "A panic ends the process, and foreign code mustn't unwind or jump past a Rattle frame." "An import can't return twice". Bazel: `cc_deps = [":shim"]` on the crate and on the binary; the image is linked "with Rust's toolchain and std even if there are only `cc_deps`, which can add a few megabytes". Foreign code runs on the caller's stack with a guard; it may count on `--foreign-stack` / `foreign_stack`, default 100 KiB (`arguments.rt:85-86`); C that overflows a thread's stack dies with SIGSEGV (status 139, `rattle/tests/ffi/overflow/BUILD.bazel`). "A program ends by libc's `exit`, which runs C's handlers and destructors while other threads go on." `#[repr(C)]` exists for structs; "`repr(C)` ... on an enum" is missing (`GUIDE.md` "What is missing"). Rattle "masks a `bool` that comes from foreign code, but not an enum".

### 4.8 Threads, statics, thread locals

- `thread_local!` works; "A `LocalKey` has a second parameter, and a proved crate that declares one needs `const_eval = True`" — set `const_eval = True` whenever you use `thread_local!` or a static that calls into the library (`GUIDE.md`).
- `#[thread_local] static` has strict rules: `a thread local starts as all zeros, so its value has to be all zeros`, `unless it is a `ThreadLocal`, a thread local may hold only numbers, `bool`s and raw pointers, with no `drop` that has a body` (`errors/thread_locals/bodies.stderr`). Use the `thread_local!` macro instead.
- "A `thread_local!`'s first value, even a `const` one, is moved through the stack at its first use. That takes up to 16 times its size with the baseline generator, so put a large one in a `Box`" (`std/README.md`).
- `spawn` "aborts when it is refused a thread"; `Builder::spawn` gives `Err` (always errno 11). `JoinHandle` drop detaches the thread. "A `Scope` has one lifetime, so its threads can't borrow the scope itself. Those of the dialect's can" — use the dialect's `std::thread::scope`.
- `available_parallelism()` exists: `rattle/library/std/src/thread/parallelism.rt:12` `pub fn available_parallelism() -> io::Result<NonZero<usize>>`.
- Clocks: `Instant::now`, `elapsed`, `sleep` "need an unconfined function" (fine in a `.rs` crate) and "panic if Linux refuses the call".

---

## 5. Run-time behavior: panics, overflow, indices, casts, floats

- **A panic aborts the process with `SIGILL`; nothing unwinds; no destructor runs** (`GUIDE.md` "Panics abort"; `REFERENCE.md` "A panic aborts"). Shell status 132 (`rattle/tests/defs.bzl:10-11`: `PANICKED = 132`). `catch_unwind` "never gives an `Err`"; `Backtrace` "has no frames"; executables "have no line or unwind tables" — so a crash gives at most the panic text, never a backtrace. `process::abort()` is the same signal (`rattle/tests/panic/src/main.rt`).
- **Message format** (`rattle/library/core/src/panicking.rt:81-108`, `abort_at`): `panicked at FILE:LINE:COL:\nTEXT\n` when a location is known, else `panicked: TEXT\n`. At most 1,024 bytes are printed, through the `report` system call (`panicking.rt:7-8`; the runtime's `_report` routine, `rattle/compiler/backend/runtime/src/lib.rt:244`). Locations exist only in an unconfined crate (`Location::Unknown` "For a call in a crate that isn't unconfined", `panicking.rt:13-18`); a `.rs` root makes the crate unconfined, `#[unconfined]` on `main` alone does not (`REFERENCE.md`). Path text is capped at 255 bytes ("a longer one loses its first folders").
- **Overflow / division / shift texts** (`panicking.rt:125-136`): `attempt to add with overflow`, `attempt to subtract with overflow`, `attempt to multiply with overflow`, `attempt to divide with overflow` (`i8::MIN / -1`, `rattle/tests/dialect/panics/divide.rt`), `attempt to calculate the remainder with overflow`, `attempt to shift left with overflow` (`1i8 << -1`, `shift.rt`), `attempt to shift right with overflow`, `attempt to negate with overflow`, `attempt to divide by zero`, `attempt to calculate the remainder with a divisor of zero`. Emitted via the lang item `failed_operator` / `failed_operator_at` (`panicking.rt:112-124`).
- **Index texts**: `index out of bounds` (`rattle/library/alloc/src/vec/editing.rt:111`, `core/src/slice/edit.rt:18`); `range out of bounds` (`core/src/slice/moves.rt:19`); `range out of bounds, or not on a char boundary` (`core/src/slice/index.rt:39`). Dialect desugaring (dialect README settings table): `a + b`, `a[i]` → "A check that aborts, and then the plain operation"; `&s[i..j]` → `s.get(i..j).unwrap()`; `x.sqrt()`, `s.split_at(n)` → "A second version of the method, with no precondition"; `a as T` → "A call into `core` that has no precondition".
- **Generic arithmetic is checked too**: `value * value` with `T: Mul` panics on overflow (`tests/dialect/panics/generic.rt`), and a plain-Rattle macro's `$value + 1` is checked when a dialect module calls it (`from_macro.rt`).
- **Casts**: integer→integer truncates/wraps (`-1i8 as u16 == 65535`), float→int saturates (`float as u8 == 255`, NaN → 0) (`tests/dialect/rules/src/main.rt:46-53`). `f64`/`f32` arithmetic may give NaN; `(zero - 1.0).sqrt().is_nan()` is true.
- **Floats available on `f32`**: `sqrt`, `abs`, `is_nan`, `to_bits`, `from_bits` (`core/src/num/floats.rt:170-200`), `exp`, `exp2`, `exp_m1`, `ln`, `log2`, `log10`, `ln_1p`, `tanh`, `sinh`, `cosh`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `cbrt`, `powf`, `sin_cos`, `log`, `hypot_nearest`, `atan2_nearest` (`core/src/num/elementary/narrow.rt:110-150, 195-242`); all go through `f64` internally ("`narrow(widen(x).$name())`"), so `exp`/`tanh` on `f32` are not cheap — prefer SIMD-friendly polynomial approximations in hot kernels. `powi`, `round`, `round_ties_even` exist on `f64` (`tests/dialect/numbers`). Float constants such as `f32::MAX`/`f32::EPSILON` live in `core/src/num/constants.rt` (not inspected here).
- **Panics that print** (`std/README.md` "Formatting and text"): `panic!`, `assert!`, `assert_eq!`, `unreachable!`, `todo!`, `unimplemented!`, `expect`, `Result::unwrap` print their message only in an unconfined crate; `Option::unwrap`, a bad index and an overflow print the library's fixed text (via `abort`), with location only in unconfined crates. `std`'s macros: `panic!()` → `explicit panic`; `unreachable!()` → `internal error: entered unreachable code` (`rattle/library/std/src/macros.rt:126-150`). `eprintln!`, `eprint!`, `dbg!` exist (`macros.rt:101-122`); `dbg!` "prints no location".
- **Panic hook** runs "only for the macros that print ..., for such a crate's `expect` and `Result::unwrap`, and for `panic_any`, not for a bad index, an `Option`'s `unwrap` or an overflow". Payload is always a `String`.
- **stdout buffering**: "buffered by lines only under an unconfined `main` that has no clause and may panic, which the compiler ends with a flush. `process::exit` flushes too, as do `expect` and the macros that panic ... Any other abort, such as a bad index's ... loses an unfinished line." Use `eprintln!` for progress, or flush `stdout` before risky code. "`io::write` goes past the buffer."
- **Exit status**: `fn main() -> u8` returns the status directly (test programs use this; `tests/dialect/rules/src/main.rt`: "The status is the first that fails, or 0"); `ExitCode`/`Result` also work; `u32` is refused.
- **Equality/order in the dialect are "loose"**: `PartialEq`/`Ord`/`Hash` "have none [no laws]"; `sort`, `HashMap`, `BTreeMap`, `BinaryHeap` are the loose module's; `f32`/`f64` compare with the usual IEEE semantics (NaN unequal). `HashMap::new()` has a fixed seed ("keys that an adversary picks can make them quadratic").
- **Debug/Display**: "A `Display` impl's `fmt` is gathered whole before your own `fmt::Write` sees it"; "An impl of `Display` with neither method overflows the stack" (`write!` streams).

---

## 6. Stack overflow and stack sizes

- **Stack overflow kills the process with `SIGTRAP`, prints nothing** (`GUIDE.md`; `REFERENCE.md`: "A stack overflow prints nothing, and dies by `SIGTRAP`"). Shell status 133 (`defs.bzl:12`: `OVERFLOWED = 133`). Running out of *table space* is also SIGTRAP; `ulimit -v`/`-d` below the table space is SIGSEGV (`arguments.rt:145-150`).
- **Sizes** (`arguments.rt:137-150`): "`ulimit -s` sets the size of the main thread's stack, and of each thread that names no size. If it exceeds memory and swap, the main thread may use all of those, and the others get `--stack-size`. If Linux refuses a size, all get `--stack-size` or less." `--stack-size BYTES` default 8 MiB ("the stack size to use when `ulimit -s` is too large"); Bazel attr `stack_size` on `rattle_binary` (`rules.bzl:339,463`). Test harness runs programs under `ulimit -s 8192` (`defs.bzl:117`). "An executable that runs out of stack, even as it starts ... stops with SIGTRAP and no message."
- **Per-thread**: `Builder::stack_size(bytes)`, `spawn_with_stack`, `join_with_stack`, `spawn_detached_with_stack` take bytes; "0 means the default, which `ulimit -s` sets. All of it is for calls, since the thread locals and the runtime's own room come on top" (`std/README.md` Threads; `library/std/src/thread/builder.rt:28`). The dialect's `Builder` "gives a stack at least 64 KiB". "A join may return before its thread has given up its stack."
- **Why frames are bigger than in Rust** (`backend/README.md` "Stack"): "A specialized function's frame has room for all its branches, so deep recursion may need more stack than with the baseline generator ... a proved dev build took three times as much as an unproved dev build, and a proved baseline build over ten times as much."
- **Things that blow the stack**: deep recursion (no tail calls except at O3 where "a call just before a return may be a jump ... An endless recursion may then spin"); dropping deeply nested `Vec<Vec<..>>`/trees (recursive drop); `==` on cyclic `Rc`/`Arc` ("compares the contents even if the pointers are equal, so a cyclic value overflows the stack"); a `Display` impl with neither `fmt` method; `thread_local!` first values (up to 16× their size on the stack); large `[T; N]` locals and returning them by value (the `table()` example in `tests/dialect/long_arrays`); chains of `async fn`s; `impl Trait` nesting "about 12 that take an iterator may nest, or 9 that take a closure".
- **Raise/avoid**: `ulimit -s unlimited` (or a large value) before running; `stack_size = "268435456"` on the rule or `--stack-size` at link; run deep work on a `Builder::stack_size(..)` thread; keep tensors in `Vec<f32>` (heap) and never put a `[f32; 784*128]` on the stack; make recursion iterative (the autograd backward pass over a topological order rather than recursive DFS, or an explicit stack `Vec<usize>`).

---

## 7. Heap exhaustion

- "When the allocator has no room, a `try_` method gives `Err`, and any other aborts" (`std/README.md` "Big ideas"). `Heap` itself "never aborts for lack of memory" (`rattle/library/heap/README.md` Limits: "it gives null"); `Box::new`, `Vec::push`, `vec!`, `spawn` abort. The abort is `alloc::out_of_memory()` → `intrinsics::heap_overflow()` (`rattle/library/alloc/src/alloc.rt:51-57`), which prints nothing (no `abort_at` call) — expect a silent death with a signal.
- `try_reserve`, `Vec::try_push`, `Box::try_new_in` (gives the value back) give `Err`; `Box::new_uninit`, `spare_capacity_mut` "have no contracts yet" but exist.
- `Vec` growth: "`push` doubles its capacity, or makes it 4 if it was 0: 8 for bytes, and 1 for elements over 1,024 bytes"; more than `isize::MAX` elements aborts; "After `reserve`, twice the length and what was asked for fits a `usize`."
- Zero-filled buffers: `vec![0.0; n]` with a *literal* zero asks the allocator for zeros ("`vec![zero; len]` writes each element unless the zero is a literal number, a byte's literal or `false`"); the macro routes literals to `from_zero` (`rattle/library/third_party/rust/std/src/vec.rt:23-28`). `Vec::zeroed`/`extend_zeroed` for any `Zeroable` type. A `vec![x; n]` with a variable `x` writes every element.
- Allocator limits (`heap/README.md`): a thread-heap block's "size and its alignment add up to at most 256 KiB"; larger blocks get their own pages "in a mapping of a multiple of 512 KiB" and freed ones "of up to 64 MiB stay resident for reuse, at most 880 MiB"; up to 64 empty 2 MiB segments (128 MiB) stay mapped; huge pages mean "one touched byte may take 2 MiB". An idle program keeps memory; `trim` is available. Linux allows ~65,000 mappings, so holding ~64 GiB of large blocks by turns "runs out of memory".
- `collect`/`from_iter` always allocate a fresh buffer even from a `Vec`'s `into_iter`; `extend_from_slice`/`resize` call `clone` even on `Copy` types (use `extend_from_copies`/`resize_with_copies`); `Vec::extend` takes "elements, or references to `Copy` ones".
- `Arc` with a full count aborts; "A full count of threads aborts, as a full heap does."

---

## 8. Type depth, tables, and limits on generic code

- "Generic code is compiled once" (`REFERENCE.md`): "A generic function takes its types' sizes and methods at run time." The executable "reserves 256 MiB of address space for the tables", `table_space` / `--table-space` to change; "Tables are never freed, and a program that fills that space aborts".
- **Type depth**: `--max-type-depth` / `--//bazel:max_type_depth`, default 128, must be the same in every step of one program. "Generic code that lays out a deeper type, or one that is too large or contains itself, aborts as it runs" — even in a proved program; concrete over-deep types are compile errors (`this uses a type that is too large, nests too deeply or holds too many others`; `this type contains itself, or this `async fn` awaits itself`). "Every 16 fields count as one level of type depth"; "Each impl behind a bound counts as a level ... a recursion that adds three impls with each call aborts after about 85 calls." A function with slots "runs out of room as it starts if its arguments nest deeper than twice `max_type_depth`" (`rattle/compiler/backend/abi/tables/README.md` Limits). Runtime failure is SIGTRAP (the `tests/language/futures/aborts` programs expect `OVERFLOWED`).
- **Recipe/table size limits** (`tables/README.md`): an item is a compile error at "about 21,800 variants with no fields, 9,300 with written discriminants, or 4,300 with a struct each ... about 21,000 scalar fields, 5,400 of distinct types, or 16,300 distinct generic calls"; no table nests deeper than 32,766.
- `dyn` lists at most 16 traits; "A tuple or a parameter list may have any length" but 17-field tuples print awkwardly (`errors/long_tuples.stderr`); "A `char` has no spare values for an enum's tag, so an `Option<char>` takes 8 bytes".
- "A const argument of more than 32 bits in a field, an impl's header, a closure or a static" has no proof (irrelevant unproved) but shows const generics are limited; "A constant index of about 100 million into `[x; N]`" exceeds limits.
- Polymorphic recursion: "speed falls off a cliff ... where arguments nest over 120 deep, and past two turns of polymorphic recursion" (`quick-specialize/README.md`).
- Compiler limits that end a build with a named option (`REFERENCE.md` "The compiler may give up"; `arguments.rt:100-134`): `--search-depth` 128, `--max-macro-depth` 128, `--max-macro-steps` 4,194,304 per item, `--max-expanded-bytes` 1 GiB, `--max-implied-bounds` 1024, `--max-nested-solvers` 8, `--max-nested-screenings` 2, `--max-guarded-alternatives` 256, `--max-constant-steps` 10,000,000, `--max-interpreted-steps` 100,000,000, `--max-interpreted-elements` 16,777,216, `--max-interpreted-block-bytes` 1 GiB. In Bazel: `--//bazel:max_macro_steps=...` etc. (`rattle/bazel/limits.bzl`).

---

## 9. Performance pitfalls that the repository documents

- **Shared generic code is slow.** The baseline generator "shares one copy of each generic function, so its code is slow"; a dev build "specializes that code and gives it registers" within `fuel` (default 1024 × function size; `--fuel`); "Everything below a shared call runs shared. So speed falls off a cliff where a short function can't afford what it reaches" (`quick-specialize/README.md` "Fuel"). "Generic code behind a `dyn` or a function pointer stays shared" and "a `dyn`'s generic method isn't bought". ⇒ For a hot generic kernel (`fn matmul<T: Float>`), prefer concrete `f32` functions, or keep generic code small; avoid `Box<dyn Fn>`/`&dyn Layer` in the inner loop; call `dyn` methods once per layer, not per element.
- **O3**: `o3 = True` + `whole_program = True` ("optimizes all of a program's crates as one, which can make it faster"); `rattle build -O3` works unproved (`REFERENCE.md` Other rules). "A function that O3 declines isn't optimized, and only a note says so" (`skills/rattle/references/large.md` step 9). `--notes` names declined functions and "each `#[inline(always)]` function outside the standard library that a loop still calls". `fuel = 0` inlines nothing (for debugging/profiling names).
- **Code shape** (`large.md`): "Keep a hot loop in a function of its own, move cold paths out, and copy fields to locals." "`#[inline(always)]` usually removes the call." "On `Simd`, casts from or to floats, integer division, and swizzles whose indices aren't literals go a lane at a time."
- **SIMD**: `Simd<T, N>` with `N` a power of two up to 64; operators need no proof; float lanes may be NaN. Generic-in-N code needs `LaneCount<N>: SupportedLaneCount` (`core/src/simd/floats.rt:17`). Float lane ops: `abs`, `simd_max`, `reduce_sum`, `mul_add`, `sqrt` (`floats.rt:28-72`); `from_slice`, `copy_to_slice`, `splat`, `from_array`, `to_array` (`simd/vector.rt:70-104`). "Lanes of `usize` have no casts or arithmetic." `swizzle`/`extract` past the end panic at run time.
- **Floats** (`large.md` step 10): `Simd` and `MaybeNan` have no NaN goals; in the dialect `f32` is just IEEE. Scalar `f32::exp`/`tanh` widen to `f64` (section 5) — slow in inner loops.
- **Collections**: `collect` reallocates; stable sort "of more than 20 items allocates"; `HashMap` fixed seed; `BTreeMap` "takes seven words"; `LazyLock` "keeps its closure beside the value"; "Only with `Global` can a `for` loop take a `&Vec` or `&mut Vec`, so use `iter()` or `iter_mut()`" with custom allocators; `vec!` listing ~200,000 elements hits `--max-macro-steps` ("write `Vec::from([..])`").
- **Formatting**: `println!` locks and formats per hole; `write_fmt` is final; a `Display` impl is gathered whole into a `String` first when printed with options. Avoid formatting in hot loops.
- **Threads**: "Dropping a `JoinHandle` detaches"; `spawn` needs `T: Drop`; `thread::join` over disjoint slices "costs few proof lines" and is the documented way to parallelize (`rattle/examples/chunks`); the dialect's `scope` lets threads borrow locals. A thread-local heap per thread: "work on what ended threads left is slower than in a heap's own pages" (up to 2.3×) — reuse long-lived worker threads instead of spawning per matmul.
- **Statics**: "A dev build ... `.rti`" caching; each use of a non-scalar constant re-runs its body — hoist tables into `static`s or build them once at run time.
- **Debugging**: executables have function names but "no line or unwind tables"; inlined functions vanish from profiles; `fuel = 0` keeps every function separate; `tools/frames` gives O3 profiles their names.

---

## 10. `macro_rules!` support and limits

- Supported: `macro_rules!` with repetitions, `$crate`, `#[macro_export]`, `#[macro_use] mod`, `line!()`, `stringify!`, `concat!`, `include_str!` (its path "can't come from a macro"), `format_args!`, derives via `macro_derive` (`rattle/tests/expansion/macro_writers.rs`; `rattle/docs/MACROS.md`). `rattle expand ROOT --crate-name NAME --output FILE` writes each expansion for reading.
- Contracts in macros (`MACROS.md`, "provisional"): a rule may write clauses/marks, but not into a `.rs` file, not in another crate, not "if it is passed an item", not in a body; "Its rule has to spell out `#[name]`". Errors: `this macro can't write a contract here; docs/MACROS.md says where one can` (`errors/dialect/rs_macros.stderr`). Irrelevant unproved, except: don't let a macro emit `#[total]` etc. in `.rs`.
- Settings follow the caller: "What a macro writes has the settings of the module that calls it. So a macro's arithmetic leaves no goal where the dialect calls it, and needs a proof where plain Rattle does" (dialect README "Macros"). A macro that must be in the dialect can write `mod m { #![dialect(Rust)] .. }`.
- Fragment limits (dialect README "Limits"): "A macro's call that is passed as an `$e:expr` has to write an expression, even in `$e;`, so pass it as `tt`s"; `$s:stmt` can't be empty, have an attribute, or be a `let`/expression with no `;`/`,`/bracket after it; "A format's argument can't be named by a keyword"; "An operator after a block that starts a statement" isn't parsed; "`derive(Debug)` beside a constant or a unit struct named `__formatter` or `__field_0`" breaks; "A macro's rule can't write both a contract and a `cfg`"; `mod $name;` only from `.rs` calls, name from the call's arguments.
- Error texts: `no rule of the macro matches these arguments`, `no macro named `product` is in scope`, `this macro's arguments or its expansion have a syntax error` (`println!("{a}", a = = x)`), `not supported yet: an item in a body, from a macro of a module in that body or one whose call a macro puts together` (`errors/expansion/macro_writer.stderr`), and ordinary type errors pointing into the rule with `note: in the macro call at FILE:L:C` (`errors/dialect/macro_places.stderr`).
- Hygiene gotcha: a local `macro_rules! assert` or a `#[macro_use] mod` redefining a prelude macro makes `assert!(..)` "could mean more than one thing" (`errors/modules/hidden_macro.stderr`).
- Limits: `--max-macro-depth` 128 (nesting and rounds), `--max-macro-steps` 4,194,304 "steps of matching and bytes of output, for one item's macros", `--max-expanded-bytes` 1 GiB. A big `vec![...]` literal or a generated table of ~200k items hits the step limit.
- A `$name` in AnTT text "has to be a whole name, with spaces around it" — only matters for contracts.

---

## 11. "no proof can be generated yet" and other prover messages: do they matter unproved?

- The texts come from the proving steps only: `rattle/compiler/cli/rattle/src/sources.rt:294` (`Error::Unsupported` → "no proof can be generated yet for {what}\nprove the function as `{}-by_hand` in proofs/"), `:155` (`Error::UncheckedClaim` for a `prove!` that nothing reaches), `rattle/compiler/proving/prover/src/generated/by_hand.rt:226`, `.../constants/cells.rt:75`, and `Error::Unanswered`/`Error::TacticFailed` ("`f` has goals that proofs/ doesn't answer"). These run in the `contracts`/`theorem`/`verdict` steps, which `--unproved`/`proved = False` skip ("It checks no proof", `backend/README.md:52`; `REFERENCE.md` `proved`: "`False` skips its proofs"). So with proofs off, the list in `rattle/compiler/proving/proof-terms/README.md` "What is unsupported" (dyn calls, closures for `map`/`filter`, statics with cells, GATs, pins, ...) does not refuse anything. It matters only if someone later turns proofs on.
- "compiler bug: the proof generated .. doesn't check" likewise never appears unproved.
- Messages that look proof-related but DO appear in unproved builds, because they come from the front end: `a value that can't be dropped is lost here` (linearity), `this needs an `unsafe` block`, `only a `const fn` can be called here`, `a `.rs` file can't have a contract or ghost code`, `ask for a tactic in proofs/`, `a macro derives this, so the type's mark wouldn't cover it` (`#[total]` on a derived type — avoid marks entirely).
- Caveat: this is inferred from which crate emits each message and from `backend/README.md`; I did not run an unproved build to confirm no prover step runs (see Open questions).

---

## 12. Prioritized DO / DON'T for a few thousand lines of unproved Rattle

**Do**
1. Write everything in `.rs` files (root `src/main.rs` or `src/lib.rs`); keep one crate per Bazel package folder with its own `BUILD.bazel`; binary rule: `rattle_binary(name = "mnist_flow", deps = ["@rattle//library/std", ":ml"], cc_deps = [":cuda_shim"], proved = False, o3 = True, whole_program = True, const_eval = True)`. Add `stack_size = "..."` if you recurse.
2. Return `u8` (or `()`) from `main`; print progress with `eprintln!`; flush or avoid buffered `println!` before anything that might abort.
3. Use `usize` for all loop bounds and indices (`(0..n).len()` only works for `usize`-like ranges; slice indices must be `usize`).
4. Hoist `len()` calls before `&mut v[..]` slicing; pre-compute indices into locals; split borrows with `split_at_mut` (two-phase borrows are weaker than rustc's).
5. Store tensors as `Vec<f32>` (heap), build zero buffers with `vec![0.0f32; n]` (literal zero ⇒ zeroed pages), never large stack arrays, never recursive drops of deep structures; make backward passes iterative.
6. For sharing autograd nodes use `Rc<RefCell<Node>>` (dialect tests use `RefCell`) or an index-based arena `Vec<Node>` — the arena avoids `Rc` cycles leaking and deep recursive drops; both are allowed.
7. Keep hot kernels monomorphic on `f32`, in small functions of their own, with `#[inline(always)]` on tiny helpers; use `Simd<f32, 8>`/`16` with `from_slice`/`copy_to_slice`/`mul_add`/`reduce_sum`; check `--notes` for functions O3 declined.
8. Build at `-O3` with `whole_program` for timing; dev builds for iteration (`--incremental`/`--watch` with `rattle build --unproved`).
9. In the FFI shim: `unsafe extern "C" { fn f(p: *const f32, n: usize) -> i32; }`, only scalars/raw pointers/`#[repr(C)]` structs, wrap each in a safe Rattle function, pass slices as pointer + length, check return codes (a C fault is a silent SIGSEGV).
10. Use checked/saturating/wrapping methods where overflow is possible (`checked_add`, `saturating_sub`, `wrapping_mul` exist: `tests/dialect/numbers`); every plain `+`/`*`/`[]` panics (aborts) on overflow/OOB.
11. For CRC32/PNG bit twiddling use `u32`/`u64` with `wrapping_*`, `rotate_left`, `to_le_bytes`/`from_le_bytes`, `leading_zeros` (all present), and shifts with amounts `< bits` (else panic).
12. Run programs under a generous `ulimit -s` and in a sandbox; interpret SIGILL (132) as a panic, SIGTRAP (133) as stack/table overflow or type-depth abort, SIGSEGV (139) as C code or `ulimit -v`.

**Don't**
1. Don't write `#![dialect(Rust)]`, `#[total]`, `#[never_panics]`, `requires`/`ensures`, `ghost`, `prove!` in `.rs` files — they are errors there. Don't name anything `requires`/`ensures`/`ghost`/`gen` if you ever move code to `.rt`.
2. Don't rely on inference from a sole impl (`x == Default::default()`, `.into()` without a target type); write the types.
3. Don't `impl Trait for &T`/`for Vec<T>`-style orphan impls, or `impl Iterator` + `impl IntoIterator` on one type; don't override `fold`/`clone_from`/other `final` methods.
4. Don't use `static mut`, `union`, `repr(packed)`, `repr(C)` enums, `include_bytes!`, `core::arch` intrinsics, `std::process::Command`, `mmap` — they don't exist (`GUIDE.md` "What is missing"). Use `include_str!` or load MNIST at run time with `std::fs`.
5. Don't compute constants that overflow, panic, allocate, make NaN, or depend on generic parameters; make them functions.
6. Don't glob-import `std::vec::*`, `core::slice::*`, `std::io::*` (unchecked functions shadow yours); don't define macros named like prelude macros.
7. Don't expect panics to be caught (`catch_unwind`), destructors to run on panic, or backtraces; don't expect `panic!` text in a `.rt`-root crate without `#[unconfined]` semantics.
8. Don't put `Box<dyn Fn>`/`&dyn Trait` calls or generic `T: Float` code in the innermost loops; don't spawn a thread per operation (thread heaps make cross-thread frees slower).
9. Don't use `(0u64..n)` ranges with `len()`, `..n` ranges in `for`, or `u32` indices.
10. Don't trust dev-build timings (fuel limits specialization); don't compare an unproved build's stack use with a proved one's (3–10× more in proved builds).
11. Don't exceed ~16 fields per struct level casually in deeply generic types, ~21,000 scalar fields, or 16 traits in a `dyn`; don't recurse polymorphically.
12. Don't hold linear plain-Rattle types (from any `.rt` module without the dialect) in dialect structs unless they are `Drop`.

---

## 13. Open questions (not determinable from the repository alone)

- Whether `rattle build --unproved` emits *any* prover-step diagnostics (section 11 is inferred from code structure, not from a run).
- The exact signal for heap exhaustion (`intrinsics::heap_overflow()`); the docs only say "aborts". Probably SIGILL like other aborts, but unverified.
- Whether the `report` system call writes to fd 2 (stderr) — the logic lists it as `sends_bytes`; stderr is implied by docs ("print a message to standard error").
- Actual stack use of a specialized O3 build for a recursive autograd walk; only qualitative statements exist.
- Whether `f32::exp` via `f64` is fast enough for a softmax over 10 classes × batch — no benchmarks in the repo.
- Precise behavior/time of `rattle build --incremental` with a multi-file crate of several thousand lines (only tests/unproved/incremental.sh shows the protocol).
