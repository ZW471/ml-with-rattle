# Rattle notes 01 — Language rules for non-proved code, and the Rust dialect

All paths below are relative to the checkout's `rattle/` folder
(`$RATTLE/`), except `skills/...`,
which is one level up. Facts are quoted from the source/tests; where docs and source disagree it is noted.

Primary sources: `tests/dialect/README.md` (dialect spec, 340 lines), `docs/GUIDE.md` ("The language",
"What is missing"), `docs/REFERENCE.md` ("Starting with no proofs", "The language", "Other rules",
"What is missing"), `skills/rattle/SKILL.md` ("Rust habits that fail"), `compiler/resolve/src/attributes.rt`,
`compiler/resolve/src/steps/derive.rt`, `compiler/cli/src/arguments.rt`, `bazel/rules.bzl`.

---

## 1. What `#![dialect(Rust)]` / a `.rs` file changes

`tests/dialect/README.md:3`: "In a module that has `#![dialect(Rust)]`, integer overflow, division by zero,
a shift that is out of range and a bad index all panic, and a panic aborts. A cast between integers
truncates, and one from a float to an integer saturates. A float may be a NaN, and types are dropped with
no `derive`. The module's submodules are in the dialect too, unless one says `#![dialect(Rattle)]`."

It is "sugar for ordinary Rattle" (desugared in the front end, README.md:5). Plain Rattle instead makes
every `+ - * / % << >> [i] &a[i..j] as` and every `f32`/`f64` operator a *proof obligation* with **no
run-time check** (`docs/GUIDE.md` "Operators need proofs"; `docs/REFERENCE.md` "Operators need a proof").
`tests/language/README.md:5`: "Outside the Rust dialect, a range's bounds are preconditions. So in a crate
with no proofs a bad range is undefined, and doesn't panic." So: **unproved plain-Rattle code is UB on
overflow/out-of-bounds; unproved dialect code panics (aborts). Always use the dialect for our library.**

Settings the dialect turns on (table at `tests/dialect/README.md:45-72`; implemented in
`compiler/resolve/src/collect/options.rt`, `compiler/types/src/settings.rt`):

| Setting | Effect in the dialect |
|---|---|
| `implicit_drop` | `struct S` ≡ `#[derive(Drop)]` (unless it has a `Drop` impl); `<T: Iterator>`, `trait A`, `dyn A` get `T: Drop`, `T::Item: Drop`, `dyn A + Drop` |
| `implicit_unconditional` | `<F: Fn()>`, `dyn Fn()`, `fn(u8)` get `+ Unconditional` (calling a closure leaves no goal) |
| `implicit_alias_bounds` | `type A<T> = <T as Neg>::Output` adds the bounds it needs |
| `implicit_twins` | `trait A: Debug` makes `dyn A` printable |
| `checked_operations` | `a + b`, `a[i]` → check that aborts, then the plain op; `&s[i..j]` → `s.get(i..j).unwrap()`; `x.sqrt()`, `s.split_at(n)` → precondition-free versions |
| `lossy_casts` | `a as T` → a `core` call with no precondition (truncate / saturate) |
| `constants_as_methods` | `const N: usize;` in a trait becomes `fn N() -> usize` in every impl (use sites unchanged: `T::N`) |
| `unsized_syntax` | `T: ?Sized`, `impl A for str`, `for [T]`, `impl dyn A`, `type Target = str` accepted (as sugar for references) |
| `loose_comparisons` | `Ord`, `<`, `HashMap`, `sort()` mean `std::lang::rust`'s law-free `LooseOrd` etc. |
| `private_in_interfaces` | `struct P; pub fn f() -> P` is accepted until a caller that can't name `P` calls `f` |
| `resetting_patterns` | `(_, &x)` matched against a reference works as in Rust (default binding modes) |
| `unconfined_by_default` | in a crate's root: a `main` with no clause makes every function `#[unconfined]`, and panics print |

README.md:74: "So in a function, no operator, cast or index leaves a goal." Constants/statics keep
Rattle's operators ("A constant or a static keeps Rattle's operators and indices, except that a static or a
scalar constant may compute a NaN").

### `.rs` files (README.md:9-17)
- "A file whose name ends in `.rs` is in the dialect with no attribute."
- "**It covers that file alone.** A `.rt` submodule of it is plain Rattle, unless that has the attribute."
- "**You can't write a contract, ghost code or `#![dialect(..)]` in it,** and nor can a macro. Marks such as
  `#[total]` count as contracts." (So no `#[total]`, `#[never_panics]`, `#[unconfined]`, `requires`,
  `ensures` in `.rs`.)
- "**As a root, it makes its crate unconfined.** Below a confined root it can't print."
- "**`ghost`, `requires`, `ensures` and `gen` are ordinary names there.**" (a `.rt` file can't use them as names;
  see `tests/dialect/scopes/src/words.rs`.)
- "**It may start with a byte order mark or a `#!` line**" (`tests/language/lexical/preamble/src/main.rs`).
- "**As a root, it makes `core` and `alloc` both name `std`,** if the crate depends on that."
  (`compiler/resolve/src/collect/options.rt:212-215` `names.add_crate_alias("core", std)`).
- Edition: "A `.rs` file gets the rules of 2024, unless `--edition` or a rule's `crate_edition` names 2015,
  2018 or 2021." All of 2024's prelude is in scope (README.md:35-40).

### Unconfined crates and printing (`docs/REFERENCE.md` "Contracts", ~line 150)
"If a crate's root is a `.rs` file, or has `#![dialect(Rust)]` and its `main` has no clause or is written by
a macro, any function there with no clause about IO is unconfined, even in a plain Rattle module. We call
that an unconfined crate. That holds for a library too, so confined code can't call those functions."
`docs/REFERENCE.md` "A panic aborts": "`panic!` and `assert!` print one only in an unconfined crate, and only
there do `expect` and `unwrap` show a value." **Recommendation: make every crate root `src/lib.rs` /
`src/main.rs` so all crates are dialect + unconfined; `println!`/`eprintln!` then work anywhere.**

### Panics (`docs/GUIDE.md` "Panics abort")
"There is no unwinding, so a panic kills the process with `SIGILL` without running any destructors... A stack
overflow silently kills the process with `SIGTRAP`." Tests run with `ulimit -s 8192` (`tests/defs.bzl:117`);
a rule has `stack_size` (bytes) for when `ulimit -s` is too large (`bazel/rules.bzl:339`).

---

## 2. Linearity, `Drop`, `Copy`

Plain Rattle (`docs/GUIDE.md` "Types are linear unless they implement Drop"): "**Linear (the default)**: A
value must be consumed exactly once, so letting it go out of scope is an error." "Type parameters are also
linear by default, so generic code that drops a `T` needs a `T: Drop` bound." `skills/rattle/SKILL.md`
"Rust habits that fail": "A struct, an enum, a type parameter, a closure parameter or a `dyn` can't go out
of scope unless it is `Drop` or `Copy`. Write `#[derive(Drop)]`, `T: Drop`, `impl Fn(u8) + Drop` and
`Box<dyn S + Drop>`."

**In the dialect none of that is needed**: `tests/dialect/rules/src/main.rt:95` `fn ignore<T>(_value: T) {}`
compiles in a `#![dialect(Rust)]` module; `tests/dialect/macros/writers/src/lib.rt` comments that the same
`fn $name<T>(_value: T) {}` "would be refused in this module, which can't drop a `T`" (plain Rattle).
`Box<dyn Fn() -> u8>`, `impl Fn() -> T + 'static`, `Vec<Box<dyn Shape>>` all appear with no `+ Drop` in
`tests/dialect/boxes/src/main.rt`, `tests/dialect/objects/src/main.rs`. No test writes `#[derive(Drop)]`
inside a `.rs` file (grep over the repo finds none); it is unnecessary there.

Boundary rules (README.md "Limits"): "**Dropping a linear value.** Rattle's linear types stay linear. So do
the parameters of a Rattle trait's method." `tests/dialect/mixed/src/main.rt`: a plain-Rattle `trait Keep {
fn keep<T>(&self, value: T) -> T; }` — "Nothing here says `Drop`, so an impl may not drop `value`"; and a
plain-Rattle impl of a dialect trait writes the bound out: `fn discard<T: Drop>(&self, _value: T) -> u8`.
Also refused: "**A `Drop` bound on an impl.** Here it would hold of every type."

Destructors (`docs/REFERENCE.md` "A type is linear unless it has Drop"): `impl Drop for X { fn drop(&mut self)
{..} }` — "The compiler drops each field after the destructor runs"; "Nothing can move a field out of a type
with a destructor, so use `mem::take`, an `Option` or `ManuallyDrop`." Example with lifetimes:
`tests/dialect/rules/src/main.rt`: `struct Digit<'a>(u32, &'a mut u32); impl Drop for Digit<'_> { fn drop(&mut
self) { *self.1 = *self.1 * 10 + self.0; } }`. Don't name your own method `drop`: "A reference is `Drop`, so
calling your own `fn drop(self)` through one finds `Drop::drop`, and is refused" (README.md lookup gotchas).

`Copy`: `#[derive(Clone, Copy)]` as in Rust; a type with a destructor can't be `Copy`. "A derived `clone`
copies, and calls no field's `clone`, if the type derives `Copy` too and has no type parameter" (README.md).

---

## 3. `#[derive(...)]` available

Derivable lang items (`compiler/resolve/src/steps/derive.rt:672-692` `impl_name`): `Clone`, `Copy`,
`Default`, `Drop`, `Eq`, `Hash`, `Ord`, `PartialEq`, `PartialOrd` (plus the dialect's `Loose*` twins they map
to, and `Send`/`Sync`/`Unpin`/`Future` internally). `Debug` is written by the expander
(`compiler/syntax/expand/src/built_in.rt:85` `"derive_debug" => debug::write(..)`).

Seen in tests: `#[derive(Debug, Clone, PartialEq)]` (`tests/first_programs/matrix_product/src/main.rt`),
`#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]` (`tests/dialect/loose/src/tight.rt`),
`#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)] enum Tree { Leaf(Tight), Branch(Vec<Tree>) }`
(`tests/dialect/loose/src/main.rs`), `#[derive(Debug, Default)]` and `#[default]` on a unit variant
(`tests/language/derives/conditions/main.rs`; checked in `compiler/resolve/src/attributes.rt` `default_variant`).
`#[derive_where(Drop)]` derives `Drop` without `T: Drop` bounds (`docs/REFERENCE.md`;
`tests/programs/keyed/oneshot/src/channel.rt:13`) — plain Rattle only.

Rules: "A derive asks its trait of each type parameter and each `T::Name`, and of nothing else"
(`tests/language/derives/conditions/main.rs:1`). Dialect: "A derived `partial_cmp` calls `cmp`, if the type
derives both and has no type parameter"; "A derived `Hash` tells variants apart by their position, as a
`usize`" (README.md "Comparisons").

---

## 4. Crate and module layout

`docs/REFERENCE.md` "A crate": `src/` code (`.rt`, or `.rs` with no contracts), `specs/`, `proofs/`,
`lemmas/` (AnTT; unused for us), `BUILD.bazel`. "The crate's root is `src/main.rt` or `src/lib.rt`";
`bazel/rules.bzl:374-381` `_root` globs `src/main.rs`|`src/main.rt` (binary) or `src/lib.rs`|`src/lib.rt`
(library) and fails if both exist. `_defaults` (rules.bzl:390-399) always adds `//library/core` to `deps`
and takes `srcs = glob(["src/**"])`.

```python
load("@rattle//bazel:rules.bzl", "rattle_library", "rattle_binary")   # tests/outside/BUILD.bazel
rattle_library(name = "tensor", deps = ["@rattle//library/std"], proved = False)
rattle_binary(name = "demo", deps = [":tensor", "@rattle//library/std"], proved = False, o3 = True)
```
Inside the Rattle repo the labels are `//library/std`. From your own module: `tests/outside/MODULE.bazel`
(`bazel_dep(name = "rattle")` + `local_path_override(module_name = "rattle", path = "../..")`),
`.bazelversion` = `9.3.1`. "The rule's name is the crate's, so it has to be an identifier"
(`docs/REFERENCE.md`); a second rule for the same source needs `NAME.o3`-style names.

Module resolution (README.md:9): "`mod name;` finds `name.rt`, `name.rs` or `name/mod.rs`, and it is an
error to have two." Submodules of `src/foo.rs` live in `src/foo/bar.rs` (`tests/dialect/rs_files`:
`src/main.rs` has `mod native;` → `src/native.rt`, which has `pub mod ported;` → `src/native/ported.rs`).
`tests/dialect/conditions/src/shapes/mod.rs` + `shapes/corners.rs` shows the `mod.rs` form.
`#[path = "other_name.rs"] mod renamed;`, `#[path = "parts"] mod in_folder { pub mod leaf; }`,
`#[cfg_attr(unix, path = "parts/unix.rs")] mod system;` — `tests/dialect/module_paths/src/main.rs`; the path
"stays in the folder of the crate's root" and "What it leads to is read as `.rs`, whatever its name"
(README.md:9; `#[path = "./parts/table.in"]` works). A module file's name drops `r#`
(`tests/language/lexical/raw_files`: `mod r#type;` → `type.rt`).

Paths & visibility: `crate::`, `super::`, `self::`, `super::super`, `use left::*` globs, `pub use`,
`pub(crate)`, `pub(super)`, `pub(in crate::outer)` (`tests/dialect/visible_in/src/main.rs`,
`tests/dialect/scopes/src/modules.rs`, `bodies.rs`). `extern crate shelf as library;` with
`#[macro_use(count)]` works (`scopes/src/main.rs`). Library preludes: `pub mod prelude { pub use
std::cmp::*; }` (`tests/dialect/exports/handlers/src/lib.rs`). Items, impls, `macro_rules!` and `mod` may
be declared inside function bodies and `const _: () = { impl .. };` blocks (`scopes/src/bodies.rs`,
`scopes/shelf/src/lib.rs`).

`core::` vs `std::`: `core` is always a dependency; `std` needs `deps = ["@rattle//library/std"]`. `use
core::ops::{AddAssign, Neg}` works in any file (`tests/dialect/rules/src/main.rt`). `Vec`, `Box`, `String`,
`HashMap`, `thread`, `fs`, `io`, `env`, `process` come via `std` (`library/std/src/` listing). Module
`std::lang::rust` holds the dialect's loose collections/threads and `std::lang::rust::native` the lawful
ones (`library/std/src/lang/rust.rt:17-39`).

Mixed-dialect crate example: `examples/ray_tracer/demo/src/main.rt` (`#![dialect(Rust)]`, `mod flaws; mod
save;` where `flaws.rs`/`save.rs` are `.rs`). Each file: `// SPDX` header, `//!` doc comment, then code.

---

## 5. Building without proofs

Bazel: `proved` (`bazel/proofs.bzl:298`, default `True`); `proved = False` "skips its proofs and its dependencies' proofs, and a verified crate can't depend on
it" (`docs/GUIDE.md`). Useful attrs (`docs/REFERENCE.md` rule table; `bazel/rules.bzl:295-340`): `o3`,
`whole_program`, `fuel`, `const_eval` ("Its constants run another crate's `const fn`, or need the layout of
another crate's type" — needed for `static X: AtomicU8 = AtomicU8::new(0)`, `Vec::new()` in a const,
`thread_local!`), `crate_features`, `crate_env`, `crate_edition`, `debug_assertions`, `stack_size`,
`table_space`, `threads`, `cc_deps`, `rust_deps`. `rules.bzl:480-481`: a binary with `cc_deps`/`rust_deps`
"needs either foreign `axioms` or `proved = False`"; `rules.bzl:237`: a program above a crate that calls
foreign code "needs `cc_deps = []`". `bazel run //PKG:NAME.dev` is for incremental *proof* checking.

CLI without Bazel (`compiler/cli/src/arguments.rt:11-40`, `README.md:40-50`):
```
rattle STEP --crate-name NAME --output FILE [OPTION]... INPUT...
  build NAME=ROOT[,DEPENDENCY]...   # "for a crate that is already built, ROOT is the .rti beside its other files"
  --unproved     # "allow an executable with no verdict; build and link require this"
  --incremental  # rebuild on each stdin line, prints `ok`/`failed`      --watch  # on file change
  --library-crates core,os,access,heap,global,alloc,std
  --feature CRATE/NAME   --edition CRATE/YEAR   --env CRATE/NAME=VALUE   --no-debug-assertions CRATE
  -O3  --whole-program  --fuel COUNT  --threads COUNT  --max-type-depth COUNT
```
```sh
bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}
build/rattle build --unproved --crate-name bank --output build/bank \
    --library-crates core,os,access,heap,global,alloc,std \
    $(for c in core os access heap global alloc std; do echo $c=bazel-bin/library/$c/$c.rti; done) \
    bank=tests/first_programs/bank/src/main.rt,core,std
```
(`tests/unproved/macro_modules.sh` shows several source crates: `low=low.rt,core app=app.rt,core,low`.)
Dev builds (default) "specialize generic code, inline small functions and allocate registers"
(`arguments.rt` ~line 100); `-O3` runs every pass. `rattle build --unproved` "needs a definition of each
`extern "Rattle"` function, such as the allocator's" — keep `std` in the crate list (`docs/REFERENCE.md`).

---

## 6. Syntax support matrix (with evidence)

| Feature | Status | Evidence |
|---|---|---|
| `?` on `Result` with `From` conversion | yes | `tests/dialect/rules/src/main.rt` `Err(Numbers(1u8))?`; `exports/handlers/src/lib.rs` `Err(Fault(..))?` |
| `?` on `Option` | yes | `tests/dialect/iterators/src/main.rt` `let first = self.items.next()?;` |
| `impl Trait` argument position | yes | `boxes/src/main.rt` `make: impl Fn() -> T + 'static`; `patterns/taken_apart/src/main.rs` `result: impl Fn() -> Result<T, E>` |
| `impl Trait` return position | yes | `constants/src/traits.rs` `fn hidden() -> impl Packed`; `objects/calls/src/main.rs` `-> impl Iterator<Item = T> + 'a` |
| closures: by-ref, `&mut` capture, `move` | yes | `iterators/src/main.rt` `map(\|digit\| { calls += 1; .. })`; `constants/src/blocks.rs` `move \|it: u8\| it & mask` |
| `Fn`/`FnMut`/`FnOnce` bounds, `Box<dyn Fn(&u8) -> u8>`, `Box<dyn FnMut..>`, `Box<dyn FnOnce..>` | yes | `objects/calls/src/main.rs` |
| closures that are `Clone` | yes | `cloned_closures/src/main.rs` |
| iterator chains (`filter/map/enumerate/skip/rev/windows/zip/chain/sum/position/copied/max/min_by_key/flatten/peekable/step_by/take/collect`) | yes | `iterators/src/main.rt`, `first_programs/word_frequency/src/main.rt` |
| own `impl Iterator` | yes (override only `size_hint`, `nth`, `nth_back`, `count`, `last`) | `iterators/src/main.rt` `Runs`; `docs/REFERENCE.md` "Other rules" |
| `as` int↔int (truncate), float→int (saturate, NaN→0), int→float, float↔float, `bool as u8`, enum `as u8`, `u8 as char` | yes | `rules/src/main.rt` `casts_wrap_and_saturate`; `numbers/src/main.rt` `casts_floats`; `conditions/src/main.rs` `Shape::Square as u8`; `tests/library/net/parsing.rt:49` `byte as char` |
| operator overloading (`Add`, `Mul`, `Neg`, `AddAssign`, `Deref`, `Index`...) | yes | `rules/src/main.rt` `impl AddAssign<i32> for Meters`, `impl Neg for Meters`, `impl Deref for Kept<T>`; `matrix_product` `T: Copy + Default + AddAssign + Mul<Output = T>` |
| `const` items, `const` blocks, `const fn` (loops, `assert!`, `match`) | yes | `constants/src/{functions,blocks,tables}.rs`; `const _: () = assert!(half(8) == 4);` |
| `static` items (immutable; atomics/`Mutex`/`Once`/`OnceLock` inside) | yes | `numbers/src/main.rt` `static EXACT: f64`; `shared_statics/src/main.rt` |
| `static mut` | **missing** | `docs/GUIDE.md` "What is missing" |
| trait `const`s | yes (become methods) | `constants/src/traits.rs` |
| const generics `<const N: usize>`, `f::<{ STEP * 10 }>()` | yes (`bool`/`char`/ints ≤64 bits) | `tests/language/items/src/main.rt`; `tests/language/README.md` |
| `where` clauses, HRTB `for<'a> &'a T: PartialEq` | yes | `matrix_product`; `loose/src/main.rs` |
| lifetimes in signatures / impls (`<'a>`, `'_`, `'static`) | yes | `labeled_tails/src/main.rs` `fn measure<'a, T>(value: &'a T, ..) -> &'a T`; `rules` `impl Drop for Digit<'_>` |
| `let`-`else` | yes | `patterns/taken_apart/src/main.rs` `let Some(it) = some(n) else { ..; return; };` |
| `if let`, `if let .. && cond` (let chains), `while let` | yes | same file: `chain`, `loops` |
| `match` guards, `x @ 3..`, or-patterns, nested or-patterns | yes | `patterns/src/slices.rt`, `taken_apart` `Some(Ok(it) \| Err(it))` |
| slice patterns `[first, .., last]`, `[_, rest @ ..]`, `ref mut` | yes | `patterns/src/{main,slices}.rt` |
| destructuring assignment `(a, b) = (b, a)`, `Port(low, .., high) = ..` | yes | `patterns/src/main.rt` `assigns_parts`; `items/src/main.rt` |
| constants as patterns | yes (with limits, README "Limits") | `patterns/src/main.rt` `(HOME, ..) => 1` |
| tuples (any arity), arrays `[T; N]`, `[x; n]`, `std::array::from_fn`, array `.map` | yes | `patterns/src/main.rt`; `tree_model/src/main.rs` `COUNTS.map(..)`; `[value; 0]` refused unless `Copy`/const (README "Limits") |
| struct update syntax `S { f: v, ..other }` | yes | `boxes/src/main.rt` `Three { second: Noisy(5), ..*boxed }` |
| recursive types via `Box`/`Vec` | yes | `boxes/src/main.rt` `next: Option<Box<Node>>`; `loose` `Branch(Vec<Tree>)` |
| `Rc`, `RefCell`, `Cell`, `Arc`, atomics | yes | `objects/calls/src/main.rs` (`RefCell::try_borrow_mut`), `derives/conditions/main.rs` (`Rc::strong_count`), `threads/src/main.rt` |
| labeled `break 'l value` from blocks/loops, `continue 'rows` | yes | `labeled_tails/src/main.rs`; `iterators/src/main.rt`; `scopes/src/bodies.rs` `labels()` |
| shadowing | yes | `scopes/src/bodies.rs` `let step: u8 = 1; .. let step: u8 = 10;` |
| literal suffixes / separators / radixes | yes: `200u8`, `0x1_0000_0000u64`, `0b1011_0110`, `1e30`, `1e39f64`, `0.5f32`, `1.` | `numbers/src/main.rt`, `tests/language/lexical/src/main.rt` |
| `char` `'.'`, `'\u{d7ff}'`, byte `b'o'`, `b"..."`, raw `r"\"`, `r##"..."##`, `br#"..."#`, `c"a"` | yes | `word_frequency`, `iterators`, `items/src/main.rt`, `lexical/src/main.rt`, README.md:40 |
| `r#keyword` names | yes (but `r#` before a non-keyword, or before `ghost`/`requires`/`ensures`, is refused) | `lexical/raw_names/main.rt`; README "Limits" |
| inline format args `{x}`, `{x:?}`, `{v:>6}`, `{:.2}`, `{:<8}`, `{:#?}` | yes | `conditions/src/main.rs`, `matrix_product`, `word_frequency`, `objects/writers` |
| `dyn Trait` objects, `&dyn`, `Box<dyn Error + Send + Sync>`, `"x".into()` for boxed errors, upcasts | yes | `objects/src/main.rs` |
| `unsafe` blocks, raw pointers, `UnsafeCell` | yes (compile); proving them needs by-hand proofs | `lasting_cells/src/main.rs`; `docs/BY_HAND.md` |
| `async`/`await` | yes, but linear futures rules; not needed | `tests/dialect/async_blocks` |
| `union`, `repr(packed)`, `repr(C)` on enums, `asm!`, `core::arch`, `include_bytes!`, proc macros, build scripts, package manager, `GlobalAlloc`, `read_volatile`, `#[link]`, `extern "system"` | **missing** | `docs/REFERENCE.md` "What is missing" |
| `mem::discriminant` of a type parameter | refused | README "Limits" |
| cast of a function to a number/raw pointer | refused (`ptr::fn_addr_eq` compares) | README "Limits" |
| `impl Trait for [T]` / `for str` / `for dyn A` | restricted: "An impl for `str` or `[T]` meets no bound"; "An impl of a trait for `dyn A`" refused → implement for `&[T]`, `Box<dyn A>` or your own struct | README "What has no size", "Limits" |
| generic constant `const MASK: usize = N - 1` | refused — make it a `fn` | README "Limits" |

`main` may return `()`, `u8`, `std::process::ExitCode`, or `Result<T: Termination, E: Debug + Drop>`
(`library/std/src/process.rt` `pub trait Termination`; the `Result` impl prints `Error: {error:?}` and
exits 1). `tests/first_programs/matrix_product/src/main.rt` `fn main() -> Result<(), String>`;
`tests/dialect/unwrapping/src/main.rs` `fn main() -> std::process::ExitCode { ExitCode::from(n) }`.
`std::process::exit(code: i32) -> !` flushes stdout (`process.rt:15`); `std::env::args()` (`env.rt:41`),
`std::time::Instant::now()/elapsed()` (`time/instant.rt:18,35`), `std::fs::{read, write, File::open,
File::create, create_dir_all}` (`fs.rt:51,71`, `fs/file.rt:58,77`, `fs/tree.rt:33`), `std::io::Write::write_all`,
`Read::read_exact/read_to_end` exist.

---

## 7. Numbers and floats

- Integer ops panic on overflow / zero divisor / out-of-range shift in the dialect (`tests/dialect/panics/{add,
  divide,shift,index,range}.rt`; `divide(-128i8, -1)` panics). `wrapping_*`, `checked_*`, `saturating_*`,
  `pow`, `div_ceil`, `leading_zeros`, `rotate_left`, `to_le_bytes`/`from_le_bytes`, `try_from`, `rem_euclid`
  exist (`tests/dialect/numbers/src/main.rt`).
- Floats: "A float may be a NaN" in the dialect; `nan != nan`, `nan as i32 == 0`, `(zero - 1.0).sqrt().is_nan()`
  (`rules/src/main.rt` `floats_may_be_nan`). `f64::NAN.max(1.0) == 1.0`, `clamp`, `round_ties_even`,
  `mul_add`, `to_bits`, `total_cmp` (`numbers/src/main.rt`; `library/core/src/num/float_values.rt:27`).
- Precondition-free float methods for both `f32`/`f64` (`library/core/src/num/floats.rt`): `is_finite
  is_infinite is_sign_negative is_sign_positive copysign min max floor ceil round round_ties_even trunc fract
  recip to_degrees to_radians mul_add abs sqrt is_nan to_bits from_bits`.
- Elementary functions: `f64` — `exp` (`num/elementary/exp.rt:395`), `exp2`, `tanh` (`exp.rt:471`), `ln`
  (`log.rt:333`), `log2`, `log10`, `powf` (`power.rt:136`), `powi` (`powi.rt:47`, both types), `cbrt`, `hypot`,
  `sin`, `cos`. `f32` (`num/elementary/narrow.rt:117-141,174-175,195,207,242`): `exp exp2 exp_m1 sinh cosh
  tanh ln log2 log10 ln_1p asinh acosh atanh sin cos tan asin acos atan cbrt atan2 hypot powf sin_cos log`.
  These f32 versions go through `f64` internally (`narrow(widen(x).$name())`). Good enough for `silu`
  (`x / (1.0 + (-x).exp())`), `gelu`, softmax, log-loss.
- Plain Rattle: `f64` arithmetic has "the result isn't NaN" goals; `MaybeNan<f64>` opts out. Irrelevant in the
  dialect: "`f64` is one type in both dialects, and here its arithmetic may give a NaN" (README.md:74).
- Casts in constants: "A cast or a `%` that gives a NaN, in a constant or a static" is refused (README "Limits").
- `Simd<T, N>` (`docs/REFERENCE.md` "Vectors"): "`N` lanes, a power of two up to 64. Its operators need no
  proof: integers wrap... a lane may become a NaN". Generic lane count needs `LaneCount<N>: SupportedLaneCount`
  and `T: Lanes<N>`. Casts from/to floats, integer `/`, and non-literal swizzles work a lane at a time.
  Start from `tests/library/simd`, `tests/prover/vectors`.

---

## 8. Comparisons, hashing, collections in the dialect

README.md "Comparisons": `PartialEq/Eq/PartialOrd/Ord/Hash` and their derives/operators "mean
`std::lang::rust`'s `LooseOrd` and so on, which have none [laws], and may compare two types. The maps, the
sets, the heap and sorting are that module's too." `library/core/src/lang/rust.rt:6`: "In the dialect, a
library's name means the one in [`names`] if that has it."
- "**`HashMap::new()` and `HashSet::new()` have a fixed seed here too**" — use `RandomState` for adversarial keys.
- "**A loose collection is another type.** `from_native` and `into_native` convert it."
- "**To tighten a type,** import the traits from `std::lang::rust::native`" (`tests/dialect/loose/src/main.rs`
  `use std::lang::rust::native::{Eq, Ord, PartialEq, PartialOrd};`). A handwritten lawful `Ord` then owes
  proofs (`docs/REFERENCE.md` "Starting with no proofs") — avoid unless proving.
- `tests/dialect/loose/src/main.rs` uses `BTreeMap`, `BinaryHeap`, `Reverse`, `HashMap`, a handwritten
  `impl Ord for Job` disagreeing with `==` — all accepted without proofs in the dialect.

---

## 9. Threads and locks in the dialect

Two APIs coexist (`library/std/src/lang/rust/thread.rt:4`: "Threads as the dialect has them. They have names,
and no levels or contracts"):
- `std::thread` **in a dialect module** = the Rust-like wrapper: `spawn(work) -> JoinHandle<T>`, `join()`
  returns `Result<T, Infallible>` ("It is always `Ok`, since a panic aborts", `thread.rt:21`), so
  `.join().unwrap()` (`tests/dialect/lasting_cells/src/main.rs`). Bounds: `F: FnOnce() -> T + Unconditional +
  Send + 'static, T: Send + Drop + 'static` (satisfied implicitly in the dialect).
- `std::lang::rust::native::thread` = Rattle's: `spawn<level l, T, F>(work: F) -> JoinHandle<T>`
  (`library/std/src/thread.rt:129`), `JoinHandle::join(self) -> T` (`thread.rt:346`, no `unwrap`),
  `thread::scope(|scope| { scope.spawn(move || ..); })` (`thread/scoped.rt:20,60`). Used in
  `tests/dialect/threads/src/main.rt` and `generic_threads/src/main.rt` (`change_all<T: Send, F: Fn(&mut T) +
  Sync>(items: &mut [T], change: &F)` spawning one scoped thread per `items.iter_mut()` element — the pattern
  for a multithreaded matmul over disjoint slices; `split_at_mut`/`chunks_mut` are the usual way).
- Locks: `std::sync::Mutex::lock()` in the dialect gives a `Result` ("none is ever poisoned",
  `library/std/src/lang/rust/sync.rt:4`); `std::lang::rust::native::sync::Mutex::lock()` gives the guard
  directly (`tests/dialect/shared_statics/src/main.rt` `*CALLS.lock() += 1`). Statics: `static TOTAL: AtomicU8
  = AtomicU8::new(28); static CALLS: Mutex<u8> = Mutex::new(0); static NAME: OnceLock<String> =
  OnceLock::new();` (same file). `thread_local! { static X: T = const { .. }; }` (`lasting_cells`).
- "Dropping a `JoinHandle` detaches its thread" (`docs/GUIDE.md`).

---

## 10. Macros

Library macros (`library/std/src/macros.rt`): `format_args` (:6), `format` (:49), `write` (:57), `writeln`
(:62), `print` (:91), `println` (:96), `eprint` (:101), `eprintln` (:106), `dbg` (:112), `panic` (:128),
`unreachable` (:134), `todo` (:142), `unimplemented` (:148), `assert` (:154), `assert_eq` (:164), `assert_ne`
(:174), `debug_assert` (:185), `debug_assert_eq` (:190). `library/core/src/macros.rt`: `matches` (:56), `cfg`
(:103), `stringify` (:133), `concat` (:139), `compile_error` (:144), `line` (:150), `column` (:156), `file`
(:162), `module_path` (:167), `env` (:173), `option_env` (:179), `include_str` (:185). `vec!`,
`vec!` is in `library/third_party/rust/std/src/vec.rt:23`, `thread_local!` in `library/std/src/thread/local_key.rt:24`, `simd_swizzle!` in `library/core/src/simd/moves.rt:11`.
Built-ins the expander itself handles: `compile_error`, `stringify`, `cfg`, `env`, `option_env`, `format_args`
family, `derive_debug` (`compiler/syntax/expand/src/built_in.rt:66-88`). `include_bytes!` does not exist.

`macro_rules!` works with `$crate`, repetitions, `#[macro_export]`, `#[macro_export(local_inner_macros)]`,
`#[macro_use]`, `pub(crate) use limit;` re-exports, macros defined in bodies, fragments `expr ident ty tt
item meta literal vis pat stmt block` (`tests/dialect/scopes/src/*.rs`, `conditions/src/main.rs`,
`inherent_impls/src/main.rs`). Rules: "What a macro writes has the settings of the module that calls it"
(README "Macros") — a macro from a plain-Rattle crate used in a dialect module leaves no goals
(`tests/dialect/panics/from_macro.rt`). `docs/MACROS.md`: a macro can't write a contract into a `.rs` file;
a macro may write `mod name;` only if the call is in a `.rs` file. `$e:expr` matches `_` and `const { .. }`
(2024 rules). No procedural macros.

---

## 11. Attributes

Whitelist (`compiler/resolve/src/attributes.rt:21-66` `check_known`, `:117-150` `check_on_item`):
- Types: `derive`, `derive_where`, `repr` (`C`, `u8`..`i64`, `usize`, `transparent`; no `packed`, no `align`),
  `non_exhaustive`, `must_use` ("Nothing reads `must_use` yet", :50), `keyed_by`, `never_zero`.
- Functions: `inline` (`#[inline]`, `#[inline(always)]`, `#[inline(never)]` — :400-401), `cold` (bare),
  `track_caller`, `must_use`, `test`, `ignore`, `should_panic` (`(expected = "..")`), and the contract marks
  `total`, `partial`, `never_panics`, `unconfined` (not in `.rs`).
- Statics: `thread_local`, `global_allocator`. Modules: `path`, `macro_use`. Crate root: `no_std` (`.rs`,
  changes nothing), `total`, `never_panics`, `targets`, `edition`, `dialect` (module-level only).
- Macros: `macro_export`, `macro_derive(attributes(..))`. FFI: `link_name`, `unsafe(no_mangle)`,
  `unsafe(export_name = "..")` (only on `extern` fns), `rust_name`, `rust_path`. Parameters: `may_dangle`.
- `#[default]` on one unit variant for `derive(Default)`. `#[doc = ".."]` / `///` fine.
- Erased with no effect: `allow`, `deny`, `forbid`, `warn` and anything under a false `cfg` (README.md:31;
  `tests/dialect/erased_attributes/src/main.rs`). Unknown attributes elsewhere are errors (`Error::UnknownAttribute`).
- `cfg`/`cfg_attr`/`cfg!` work in `.rs` files (and macros they call) on items, fields, variants, params,
  statements, expressions, match arms, array elements (`tests/dialect/conditions/src/main.rs`). Only
  `feature = ".."`, `test`, `debug_assertions` are variable; `unix`/`target_pointer_width = "64"` are fixed
  by the target. `.rt` files have only `cfg(test)`.

Tests (`tests/runner/README.md`): "A `#[test] fn name() { .. }` passes if it returns. Each runs in a process
of its own"; may return `Result`/`u8`; `#[should_panic]`, `#[ignore]`; `#[cfg(test)]` items; Bazel
`rattle_test(name, crate)` runs them; `test_deps`, `unproved_tests` attrs; "In an unconfined crate `assert!`
prints". Note `program_test`/`rattle_test` are in `tests/defs.bzl` and `bazel/rules.bzl:523`.

---

## 12. Lookup and typing gotchas that will bite a tensor library (README "Gotchas in lookup", "Limits")

- "In either dialect, a call takes the first method that fits... To be sure of one, call it through its
  trait, as `Trait::name(&value)`." "The library's extra methods come before your trait's" (e.g. `try_push`
  on `Vec`); `<&[T]>::len` is always the library's. Don't name own trait methods `len`, `get`, `index`,
  `drop`, `clone`, `into`, `max`, `min`, `sum`, `call`.
- Globs: "`use std::vec::*` in a function hides your own of those names, so an unproved build can read out
  of bounds" (`at`, `extend_from_own`); the same for globs of `core::slice`, `std::io`, `std::alloc`.
- "If only later code shows an operand's type, it gets the other's... Write that operand's type" — annotate
  closure params like `|x: f32, y: f32|`. "The operand of `!` or `-` gets no expected type."
- Literal typing: `let mut i = 0` may become `i32`; untyped float literals default to `f64` — write `0.0f32`
  / `let mut acc: f32 = 0.0;` in `f32` kernels.
- "**Inference asks for an annotation when a bound and an impl could each decide a type**"; "No impl decides
  what a `&_` or a `Box<_>` points to" (`docs/REFERENCE.md` "Other rules").
- `a += b` "evaluates `b` first on numbers, and `a` first on any other type, or if `b` is a reference"
  (README "Why operations are rewritten"; `tests/dialect/compound_assignments/src/main.rs`).
- Indexing: `m[i][j]` refused if `j` can move the slice `m`; a `Box` on the way to an index wants its own
  `let` (README "Limits"). `Vec<Vec<T>>` indexing like `result.cells[i][j] += a[i][k] * b[k][j]` is fine
  (`matrix_product`). Prefer one flat `Vec<f32>` + `i * cols + j` anyway.
- Generic code "is compiled once" and "takes its types' sizes and methods at run time"
  (`docs/REFERENCE.md`); dev builds specialize with `--fuel`. Keep hot kernels non-generic (`f32`, fixed
  `Simd<f32, 8>`), put them in `#[inline(never)]` functions, and let O3 (`o3 = True`) optimize.
- "A returned `impl Trait` holds the impls that its function was given, so its size multiplies as such calls
  nest. About 12 that take an iterator may nest, or 9 that take a closure" — don't build deep lazy
  iterator-adapter stacks across functions; materialize into `Vec`.
- Every type has a size; `&[T]`/`Box<dyn A>` are two-word library structs. "A `?Sized` parameter or a
  trait's `Self` by value" is accepted since every type has a size. `type_name` needs `T: Any`.
- Panic/abort means no `catch_unwind`, no destructors on panic, no `Result` from `join` to inspect.
- A `for` loop "drops its iterator" (fine in dialect). An early `break` drops the remaining items
  (`tests/dialect/iterators/src/main.rt` `early_exit_drops_the_rest`).
- Tables for generic code: "An executable reserves 256 MiB of address space for the tables" (`table_space`
  attr); under a low `ulimit -v` it dies by `SIGSEGV`.
- Type depth limit 128 (`--max-type-depth`); deeply nested generics/closures abort at run time.
- Constants: "Each use of a constant that isn't a scalar, and has no loop or call, runs its body"; a long
  table constant is "read where it lies" (`constants/src/tables.rs`), but prefer `static` for big arrays.
- `Vec` and `Box` take an allocator parameter (`Vec<T, A>`); `String`, maps, `Rc`, `Arc` don't
  (`docs/REFERENCE.md` "What is missing") — write `Vec<f32>` and let the default apply.

---

## 13. FFI syntax (language level; see the FFI topic for the C shim)

`compiler/backend/abi/ffi/README.md`: `unsafe extern "C" { fn strlen(text: *const c_char) -> usize;
#[link_name = "htons"] safe fn swap_bytes(value: u16) -> u16; }` — "A function is `unsafe` unless it is marked
`safe`." Arguments: numbers, `bool`, `char`, raw pointers, references, `NonNull`, `extern "C" fn`, `Option` of
those, `#[repr(C)]` structs (no `align`), integer-`repr` enums; "A slice parameter is two of C's: its address
and its length." Exports: `#[unsafe(no_mangle)] pub extern "C" fn area(size: Size) -> f64`. Bazel: `cc_deps`
on the crate with the `extern` block and on the binary above it; the binary then needs `proved = False`.

---

## 14. Rust-to-Rattle checklist (non-proved, dialect)

1. Name every source file `.rs` (roots `src/lib.rs` / `src/main.rs`); or `.rt` with `#![dialect(Rust)]` as
   the first item. Never leave a `.rt` file without the attribute — its arithmetic becomes unchecked UB.
2. `BUILD.bazel`: `rattle_library`/`rattle_binary` with `deps = ["@rattle//library/std"]` and
   `proved = False`; add `const_eval = True` if a `static`/`const` calls the library (`AtomicU8::new`,
   `Vec::new()`, `thread_local!`); `cc_deps = [...]` for `extern "C"`; `o3 = True`, `whole_program = True`
   for speed; `stack_size` if recursion is deep.
3. No `#[total]`, `#[unconfined]`, `requires`/`ensures`, `ghost`, `#![targets]` in `.rs` files. `#[inline]`,
   `#[inline(always|never)]`, `#[cold]`, `#[test]`, `#[repr(C|u8|transparent)]`, `#[derive(..)]`, `#[cfg]`,
   `#[path]`, `#[track_caller]`, `#[must_use]` are fine; `#[allow(..)]` is ignored.
4. Derives available: `Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash` (+ `Drop`,
   unnecessary in the dialect). `#[default]` on a unit variant.
5. Types are dropped implicitly in the dialect, including `T` parameters, closures and `dyn`. Only when a
   plain-Rattle trait (incl. library traits) is implemented or called across the boundary do `T: Drop`
   bounds matter.
6. Comparisons/collections are the law-free `std::lang::rust` ones; `HashMap::new()` has a fixed seed.
   `std::thread::spawn(..).join()` returns a `Result` (always `Ok`); `std::sync::Mutex::lock()` returns a
   `Result`; or import `std::lang::rust::native::{thread, sync}` for `join() -> T` and `lock() -> Guard`.
7. `main` may return `()`, `u8`, `ExitCode`, `Result<(), E: Debug>`. Panics abort (SIGILL) without
   destructors and print only in unconfined (`.rs`-root) crates; stack overflow is SIGTRAP.
8. Casts: `as` truncates ints, saturates float→int (NaN→0), rounds float→float; never panics. Shifts by
   ≥ width, `/ 0`, `MIN / -1`, overflow, bad index, bad range all panic.
9. Write literal types in kernels (`0.0f32`, `|x: f32|`), avoid `use std::vec::*` globs, avoid method names
   the library owns, and call ambiguous methods as `Trait::method(&v)`.
10. Not available: `static mut` (use atomics/`Mutex`/`OnceLock` statics), `union`, `repr(packed)`,
    `include_bytes!` (use `std::fs::read` at run time or `include_str!`), `std::process::Command`, proc
    macros, `catch_unwind`, `mem::discriminant::<T>()`, fn-pointer→integer casts, `impl Trait for [T]`
    (implement for `&[T]`/own struct), generic-dependent `const`s (make them `fn`s), `[v; 0]` for non-`Copy`.
11. Deep iterator-adapter nesting across functions (> ~9-12 levels) and deep generic nesting (type depth 128)
    can be refused or abort; prefer explicit `for` loops over flat `Vec<f32>` with `chunks_exact`,
    `split_at_mut`, and `Simd<f32, N>` for the inner products.
12. Floats: `f32`/`f64` have `exp ln tanh powf powi sqrt abs max min mul_add floor round to_bits from_bits
    total_cmp`; NaN is allowed and propagates as in Rust.
13. Keep `#[test]` functions in the crate (`rattle_test` runs them, each in its own process); `assert_eq!`
    prints values only in unconfined crates.
14. For fast iteration: `rattle build --unproved --incremental ...` or Bazel with `proved = False`; a
    proved crate can never depend on an unproved one, so keep the whole project unproved.
